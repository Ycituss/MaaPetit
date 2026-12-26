// MaaPetit-Labels — transparent, passive inventory viewer, AGPL-3.0-only.
// Build with the .NET Framework 4.x compiler. No game input or memory access.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32.SafeHandles;

static class Native {
    [StructLayout(LayoutKind.Sequential)] public struct Rect { public int l,t,r,b; }
    [StructLayout(LayoutKind.Sequential,Pack=1)] public struct Blend { public byte op,flags,alpha,format; }
    [StructLayout(LayoutKind.Sequential)] public struct Header {
        public int size,w,h;
        public ushort planes,bits;
        public int compression,bytes,x,y,colors,important;
    }
    [DllImport("user32")] public static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("user32")] public static extern bool SetProcessDPIAware();
    [DllImport("user32")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32")] public static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32",CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr h,StringBuilder text,int size);
    [DllImport("user32",CharSet=CharSet.Unicode)] public static extern int GetClassName(IntPtr h,StringBuilder text,int size);
    [DllImport("user32")] public static extern bool GetClientRect(IntPtr h,out Rect rect);
    [DllImport("user32")] public static extern bool ClientToScreen(IntPtr h,ref Point p);
    [DllImport("user32")] public static extern IntPtr GetDC(IntPtr h);
    [DllImport("user32")] public static extern int ReleaseDC(IntPtr h,IntPtr dc);
    [DllImport("user32")] public static extern bool RegisterHotKey(IntPtr h,int id,int mods,int key);
    [DllImport("user32")] public static extern bool UnregisterHotKey(IntPtr h,int id);
    [DllImport("user32")] public static extern bool PostMessage(IntPtr h,int msg,IntPtr wp,IntPtr lp);
    [DllImport("user32")] public static extern bool UpdateLayeredWindow(IntPtr h,IntPtr dest,ref Point pos,ref Size size,IntPtr src,ref Point origin,int key,ref Blend blend,int flags);
    [DllImport("user32")] public static extern bool SetWindowPos(IntPtr h,IntPtr z,int x,int y,int w,int k,uint flags);
    [DllImport("gdi32")] public static extern IntPtr CreateCompatibleDC(IntPtr h);
    [DllImport("gdi32")] public static extern IntPtr CreateDIBSection(IntPtr dc,ref Header hdr,uint type,out IntPtr data,IntPtr section,uint offset);
    [DllImport("gdi32")] public static extern IntPtr SelectObject(IntPtr h,IntPtr o);
    [DllImport("gdi32")] public static extern bool DeleteObject(IntPtr h);
    [DllImport("gdi32")] public static extern bool DeleteDC(IntPtr h);
    [DllImport("gdi32")] public static extern int SetStretchBltMode(IntPtr h,int mode);
    [DllImport("gdi32")] public static extern bool SetBrushOrgEx(IntPtr h,int x,int y,IntPtr old);
    [DllImport("gdi32")] public static extern bool GdiFlush();
    [DllImport("gdi32")] public static extern bool BitBlt(IntPtr d,int x,int y,int w,int h,IntPtr s,int sx,int sy,uint rop);
    [DllImport("gdi32")] public static extern bool StretchBlt(IntPtr d,int x,int y,int w,int h,IntPtr s,int sx,int sy,int sw,int sh,uint rop);

    public static Rectangle Game() {
        IntPtr h=GetForegroundWindow();
        if(h==IntPtr.Zero) return Rectangle.Empty;
        var text=new StringBuilder(128);
        GetWindowText(h,text,text.Capacity);
        if(text.ToString()!="星布谷地" && text.ToString()!="Petit Planet") return Rectangle.Empty;
        GetClassName(h,text,text.Capacity);
        if(text.ToString()!="UnityWndClass") return Rectangle.Empty;
        Rect r; Point pt=Point.Empty;
        if(!GetClientRect(h,out r)||!ClientToScreen(h,ref pt)||r.b<540||r.r<800) return Rectangle.Empty;
        int w=(int)Math.Round(720.0*r.r/r.b);
        if(w<880 || w>3840) return Rectangle.Empty;
        return new Rectangle(pt.X,pt.Y,r.r,r.b);
    }
}

sealed class Item {
    public int X,Y;
    public string Name;
    public Color Tint=Color.Empty;
    public bool Matches(string query) {
        return !String.IsNullOrEmpty(query) && Name.IndexOf(query,StringComparison.OrdinalIgnoreCase)>=0;
    }
    // Compare to the last painted pixels, never to an accumulated offset.
    // A changed row, tint, hover, search HUD or layout needs a new drawing.
    public static bool Translation(List<Item> drawn,List<Item> items,char mode,out Point offset) {
        offset=Point.Empty;
        if(drawn==null || drawn.Count!=items.Count || items.Count==0 || (mode!='E' && mode!='S')) return false;
        int dx=items[0].X-drawn[0].X,dy=items[0].Y-drawn[0].Y;
        if(mode=='S'?dy!=0:dx!=0) return false;
        for(int i=0;i<items.Count;i++) {
            Item a=items[i],b=drawn[i];
            if(a.Name!=b.Name || a.Tint!=b.Tint || a.X-b.X!=dx || a.Y-b.Y!=dy) return false;
        }
        offset=new Point(dx,dy);
        return true;
    }
    public static List<Item> Parse(string result) {
        var items=new List<Item>();
        var parts=result.Split('|');
        for(int i=1;i<parts.Length;i++) {
            var s=parts[i].Split(new char[]{','},3);
            if(s.Length!=3) continue;
            var tag=new Item{X=int.Parse(s[0]),Y=int.Parse(s[1]),Name=s[2]};
            if(tag.Name.Length>8 && tag.Name[0]=='#' && tag.Name[7]==':') {
                tag.Tint=ColorTranslator.FromHtml(tag.Name.Substring(0,7));
                tag.Name=tag.Name.Substring(8);
            }
            items.Add(tag);
        }
        return items;
    }
}

// Probe the toolbar and purchase dialogue. The full grid is sampled only
// after detecting a supported toolbar, excluding the bottom 20 units.
sealed class Reader : IDisposable {
    Process worker;
    Stream input;
    Bitmap crop,dialogue;
    public bool Warning;
    char mode='-';
    byte[] payload;
    public string Count;
    readonly Surface scratch;
    public Reader(string home,bool offline=false,Surface shared=null) {
        scratch=shared;
        string file=Path.Combine(home,"python","python.exe");
        var info=new ProcessStartInfo(file,"-B -I -X utf8 -u \""+Path.Combine(Program.Here,"recognizer.py")+"\"");
        if(offline) info.Arguments+=" --offline";
        info.WorkingDirectory=Program.Here;
        info.CreateNoWindow=true;
        info.UseShellExecute=false;
        info.RedirectStandardInput=true;
        info.RedirectStandardOutput=true;
        info.RedirectStandardError=true;
        info.StandardOutputEncoding=Encoding.UTF8;
        info.StandardErrorEncoding=Encoding.UTF8;
        info.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="1";
        info.EnvironmentVariables["OMP_NUM_THREADS"]="1";
        worker=Process.Start(info);
        input=worker.StandardInput.BaseStream;
        try {
            string status=Answer();
            if(!status.StartsWith("READY2 ")) throw new Exception("识别器启动失败");
            Count=status.Substring(7);
        } catch { Dispose(); throw; }
    }
    string Answer() {
        var task=worker.StandardOutput.ReadLineAsync();
        if(!task.Wait(15000)) throw new Exception("等待图标识别超时，请重新启动。");
        string result=task.Result;
        if(result!=null) return result;
        string error=worker.StandardError.ReadToEnd().Trim();
        if(error.Length>400) error=error.Substring(error.Length-400);
        throw new Exception("识别器已停止。\n"+error);
    }
    // Box average over every source pixel at exactly 3x scale.
    static unsafe bool Reduce3(Surface frame, byte[] buffer, int start, int width, int height) {
        int stride=frame.Image.Width;
        if(frame.Bits==IntPtr.Zero || width<1 || height<1 || stride<3*width || frame.Image.Height<3*height ||
           start<0 || (long)start+4L*width*height>buffer.Length) throw new ArgumentOutOfRangeException();
        // Red/blue sums fit in 12 bits each. Subtraction cancels the carries
        // from blue and the unused alpha channel never reaches the green sum.
        uint changed=0;
        uint* a=(uint*)frame.Bits;
        fixed(byte* dst=&buffer[start]) {
            uint* outp=(uint*)dst;
            for(int y=0;y<height;y++,a+=stride*3-width*3) {
                uint* b=a+stride;
                uint* c=b+stride;
                uint* stop=outp+width;
                while(outp<stop) {
                    const uint mask=0xff00ff;
                    uint sum=a[0]+a[1]+a[2]+b[0]+b[1]+b[2]+c[0]+c[1]+c[2];
                    uint rb=(a[0]&mask)+(a[1]&mask)+(a[2]&mask)+(b[0]&mask)+(b[1]&mask)+(b[2]&mask)+(c[0]&mask)+(c[1]&mask)+(c[2]&mask);
                    uint g=((sum-rb)>>8)&4095;
                    uint value=((rb&4095)+4)/9 | (((g+4)/9)<<8) | ((((rb>>16)+4)/9)<<16);
                    changed|=*outp^value;
                    *outp++=value;
                    a+=3;b+=3;c+=3;
                }
            }
        }
        return changed==0;
    }
    static readonly byte[] RepeatFrame={0,0,0,0,2,0,0,0};
    bool canRepeat;
    string verified;
    long reuseUntil;
    [DllImport("msvcrt.dll",CallingConvention=CallingConvention.Cdecl)]
    static extern unsafe int memcmp(IntPtr src,byte* dst,UIntPtr length);
    unsafe bool Copy(Bitmap dest,Rectangle area,IntPtr src,Bitmap sample,int at) {
        using(var g=Graphics.FromImage(dest)) {
            if(sample==null) {
                var dc=g.GetHdc();
                try {
                    Native.SetStretchBltMode(dc,4);
                    Native.SetBrushOrgEx(dc,0,0,IntPtr.Zero);
                    if(!Native.StretchBlt(dc,0,0,dest.Width,dest.Height,src,area.X,area.Y,area.Width,area.Height,0x00CC0020))
                        throw new System.ComponentModel.Win32Exception();
                } finally {g.ReleaseHdc(dc);}
            } else {
                g.InterpolationMode=InterpolationMode.HighQualityBilinear;
                g.PixelOffsetMode=PixelOffsetMode.Half;
                g.DrawImage(sample,new Rectangle(0,0,dest.Width,dest.Height),area,GraphicsUnit.Pixel);
            }
        }
        var lockData=dest.LockBits(new Rectangle(0,0,dest.Width,dest.Height),ImageLockMode.ReadOnly,PixelFormat.Format32bppRgb);
        try {
            int size=checked(dest.Width*dest.Height*4);
            if(lockData.Stride!=dest.Width*4 || at<0 || size>payload.Length-at)
                throw new InvalidOperationException("Invalid capture dimensions");
            if(canRepeat) {
                fixed(byte* ptr=&payload[at]) {
                    if(memcmp(lockData.Scan0,ptr,(UIntPtr)size)==0) return true;
                }
            }
            Marshal.Copy(lockData.Scan0,payload,at,size);
            return false;
        }
        finally {dest.UnlockBits(lockData);}
    }
    public void Reset() {mode='-';canRepeat=false;}
    public string PreviewCounts() {
        input.Write(new byte[]{0,0,0,0,1,0,0,0},0,8);
        input.Flush();
        return Answer();
    }
    public bool ClearCollection() {
        Reset();
        input.Write(new byte[8],0,8);
        input.Flush();
        return Answer()=="CLEARED";
    }
    string Exchange(Rectangle box, Bitmap sample) {
        double s=box.Height/720.0;
        int w=(int)Math.Round(box.Width/s);
        if(w<880 || w>3840) throw new Exception("请选择横屏游戏截图。");
        int width=mode=='-'?202:mode=='B'?430:w;
        int top=mode=='S'?485:mode=='B'?46:mode=='G'?700:200;
        bool shop=mode=='-'||mode=='G';
        int at=8+4*width*(700-top),length=at+(shop?574*175*4:0);
        if(payload==null||payload.Length!=length) {payload=new byte[length];canRepeat=false;}
        bool repeated=false;
        if(shop && dialogue==null) dialogue=new Bitmap(574,175,PixelFormat.Format32bppRgb);
        // One screen read into the same DIB used to upload the transparent
        // layer. Windows retains the published layer until the next upload.
        // The circular bag uses the original HALFTONE filter at its
        // clipping boundaries. Only use the box filter for 4K build tiles.
        bool full=sample==null && scratch!=null && (mode=='S'||mode=='E') &&
                  box.Height==2160 && box.Width==3840;
        if(!full && top<700 && (crop==null||crop.Width!=width||crop.Height!=700-top)) {
            if(crop!=null) crop.Dispose();
            crop=new Bitmap(width,700-top,PixelFormat.Format32bppRgb);
        }
        Buffer.BlockCopy(BitConverter.GetBytes(w),0,payload,0,4);
        Buffer.BlockCopy(BitConverter.GetBytes((int)mode),0,payload,4,4);
        var area=Rectangle.FromLTRB(width==w?box.Left:box.Right-(int)Math.Round(width*s),
            box.Top+(int)Math.Round(top*s),box.Right,box.Top+(int)Math.Round(700*s));
        var src=sample==null?Native.GetDC(IntPtr.Zero):IntPtr.Zero;
        try {
            if(full) {
                lock(scratch) {
                    var display=Paint.Region(box,mode);
                    scratch.Reserve(new Size(Math.Max(area.Width,display.Width),Math.Max(area.Height,display.Height)));
                    if(!Native.BitBlt(scratch.DC,0,0,area.Width,area.Height,src,area.Left,area.Top,0x00CC0020)
                        || !Native.GdiFlush()) throw new System.ComponentModel.Win32Exception();
                    repeated=Reduce3(scratch,payload,8,width,700-top) && canRepeat;
                }
            } else if(top<700) repeated=Copy(crop,area,src,sample,8) && !shop;
            if(shop) {
                var bubble=Rectangle.FromLTRB(box.Left+(int)Math.Round((w/2-287)*s),box.Top+(int)Math.Round(480*s),
                    box.Left+(int)Math.Round((w/2+287)*s),box.Top+(int)Math.Round(655*s));
                Copy(dialogue,bubble,src,sample,at);
            }
        }
        finally {if(src!=IntPtr.Zero) Native.ReleaseDC(IntPtr.Zero,src);}
        // Equality covers every normalised pixel, including controls and
        // quantities. The worker still runs its inventory stability checks.
        if(repeated && verified!=null && Stopwatch.GetTimestamp()<reuseUntil)
            return verified;
        var message=repeated?RepeatFrame:payload;
        long sent=Stopwatch.GetTimestamp();
        input.Write(message,0,message.Length);
        input.Flush();
        string result=Answer();
        Warning=result.StartsWith("!");
        string line=Warning?result.Substring(1):result;
        bool sampled=line.StartsWith("=");
        if(sampled) line=line.Substring(1);
        canRepeat=!shop && line[0]==mode && line.Length>1;
        // Keep the next quantity reading on schedule (130 ms). Never skip
        // a changed pixel, an incomplete grid or a pending error.
        verified=canRepeat && sampled && !Warning?line:null;
        reuseUntil=sent+Stopwatch.Frequency/9;
        return line;
    }
    public string Read(Rectangle box, Bitmap sample) {
        bool probe=mode=='-';
        string line=Exchange(box,sample);
        mode=line[0];
        if(probe && mode!='-' && mode!='G') {
            if(sample==null && Native.Game()!=box) {Reset();return "-";}
            line=Exchange(box,sample);
            mode=line[0];
        }
        return line;
    }
    public void Dispose() {
        if(input!=null) input.Close();
        if(worker!=null) {
            if(!worker.WaitForExit(1500)) worker.Kill();
            worker.Dispose();
        }
        if(crop!=null) crop.Dispose();
        if(dialogue!=null) dialogue.Dispose();
    }
}

// Retain a single premultiplied surface for the active layout. Compositing
// a new frame never allocates or copies a full 4K backing bitmap.
sealed class Surface : IDisposable {
    public IntPtr DC,Bits;
    public void Reserve(Size size) {
        if(Image==null || size.Width>Image.Width || size.Height>Image.Height ||
           (long)Image.Width*Image.Height>2L*size.Width*size.Height)
            Ensure(size);
    }
    public Bitmap Image;
    IntPtr dib,old;
    public void Ensure(Size size) {
        if(Image!=null && Image.Size==size) return;
        Dispose();
        var header=new Native.Header{size=40,w=size.Width,h=-size.Height,planes=1,bits=32};
        DC=Native.CreateCompatibleDC(IntPtr.Zero);
        IntPtr data;
        dib=Native.CreateDIBSection(DC,ref header,0,out data,IntPtr.Zero,0);
        if(dib==IntPtr.Zero) {Dispose();throw new System.ComponentModel.Win32Exception();}
        old=Native.SelectObject(DC,dib);
        Bits=data;
        Image=new Bitmap(size.Width,size.Height,size.Width*4,PixelFormat.Format32bppPArgb,data);
    }
    public void Dispose() {
        Bits=IntPtr.Zero;
        if(Image!=null) {Image.Dispose();Image=null;}
        if(old!=IntPtr.Zero) {Native.SelectObject(DC,old);old=IntPtr.Zero;}
        if(dib!=IntPtr.Zero) {Native.DeleteObject(dib);dib=IntPtr.Zero;}
        if(DC!=IntPtr.Zero) {Native.DeleteDC(DC);DC=IntPtr.Zero;}
    }
}

static class Paint {
    static GraphicsPath Round(float x,float y,float w,float h,float r) {
        var p=new GraphicsPath(); float d=2*r;
        p.AddArc(x,y,d,d,180,90); p.AddArc(x+w-d,y,d,d,270,90);
        p.AddArc(x+w-d,y+h-d,d,d,0,90); p.AddArc(x,y+h-d,d,d,90,90);
        p.CloseFigure();return p;
    }
    public static Rectangle Region(Rectangle box,char mode,bool searching=false) {
        float s=box.Height/720f;
        if(mode=='B') return new Rectangle(box.Right-(int)Math.Ceiling(435*s),box.Top,(int)Math.Ceiling(435*s),(int)Math.Ceiling(642*s));
        if(mode=='G') return new Rectangle(box.Left+box.Width/2-(int)(302*s),box.Top+(int)(475*s),(int)(604*s),(int)(198*s));
        int y=(int)((searching?(mode=='E'?155:440):(mode=='E'?292:569))*s);
        return new Rectangle(box.Left,box.Top+y,box.Width,box.Height-y);
    }
    public static void Render(Surface surface,Rectangle box,Rectangle region,string result,int hover,bool single,string query="") {
        char mode=result[0];
        var list=Item.Parse(result);
        bool shop=mode=='G';
        bool search=(mode=='S'||mode=='E') && !String.IsNullOrWhiteSpace(query);
        if(shop || search) single=false;
        float s=box.Height/720f;
        surface.Reserve(region.Size);
        using(var g=Graphics.FromImage(surface.Image))
        using(var format=new StringFormat(StringFormat.GenericTypographic)) {
            g.Clear(Color.Transparent);
            format.Alignment=StringAlignment.Center;
            format.LineAlignment=StringAlignment.Center;
            format.FormatFlags|=StringFormatFlags.NoWrap | StringFormatFlags.NoClip;
            g.SmoothingMode=SmoothingMode.AntiAlias;
            g.TextRenderingHint=TextRenderingHint.AntiAliasGridFit;
            g.TranslateTransform(box.Left-region.Left,box.Top-region.Top);
            if(search) {
                int hits=list.FindAll(t=>t.Matches(query)).Count;
                string summary="查找  "+query+"   ·   本屏 "+hits+" 个    Ctrl+F";
                float cy=(mode=='S'?461:176)*s;
                using(var font=new Font("Microsoft YaHei UI",12*s,FontStyle.Bold,GraphicsUnit.Pixel))
                using(var bg=new SolidBrush(Color.FromArgb(235,36,46,47)))
                using(var ink=new SolidBrush(Color.FromArgb(255,226,122))) {
                    float width=g.MeasureString(summary,font,900,format).Width+32*s;
                    using(var pill=Round((box.Width-width)/2,cy-12*s,width,24*s,12*s))
                        g.FillPath(bg,pill);
                    g.DrawString(summary,font,ink,new PointF(box.Width/2,cy),format);
                }
            }
            for(int i=0;i<list.Count;i++) {
                bool active=i==hover;
                if(single && !active) continue;
                Item tag=list[i];
                bool hit=search && tag.Matches(query);
                float h=shop?23:single?20:(mode=='B'?13:mode=='S'?18:14);
                float max=shop?180:single?164:(mode=='B'?66:83);
                float center=tag.X;
                float y=shop?tag.Y:tag.Y-(mode=='B'?34.2f:mode=='S'?54:43.5f);
                float ideal=shop?15:single?13.5f:(mode=='B'?10:mode=='S'?11.5f:10.5f);
                string text=tag.Name;
                if(!single && text.StartsWith("创想卡·")) text="卡·"+text.Substring(4);
                float size=Math.Min(ideal,(max-5)/Math.Max(text.Length,1));
                using(var font=new Font("Microsoft YaHei UI",size*s,FontStyle.Bold,GraphicsUnit.Pixel)) {
                    float width=Math.Min(max,Math.Max(27,g.MeasureString(text,font,1000,format).Width/s+7));
                    center=Math.Min((box.Width/s)-width/2-1,Math.Max(width/2+1,center));
                    float left=(center-width/2)*s,top=(y-h/2)*s;
                    Color bg=active?Color.FromArgb(253,255,218,116):Color.FromArgb(239,43,47,43);
                    Color fg=active?Color.FromArgb(65,44,25):Color.FromArgb(255,250,227);
                    if(shop) {
                        bg=Color.FromArgb(255,26,89,83);
                        fg=Color.FromArgb(255,253,220);
                    } else if(hit) {
                        bg=Color.FromArgb(255,224,82);
                        fg=Color.FromArgb(53,39,18);
                    } else if(search && !active) {
                        fg=Color.FromArgb(175,231,231,220);
                    }
                    if(!tag.Tint.IsEmpty) {
                        bg=tag.Tint;
                        fg=(bg.R*299+bg.G*587+bg.B*114)>143000 ? Color.FromArgb(33,30,33):Color.White;
                    }
                    if(hit || (active && !tag.Tint.IsEmpty)) {
                        using(var frame=Round(left-1.1f*s,top-1.1f*s,(width+2.2f)*s,(h+2.2f)*s,h*.48f*s))
                        using(var halo=new Pen(Color.FromArgb(255,56,39,18),3.9f*s))
                        using(var gold=new Pen(Color.FromArgb(255,240,92),2.0f*s)) {
                            g.DrawPath(halo,frame);g.DrawPath(gold,frame);
                        }
                        if(hit) {
                            // Keep the centre and quantity free of overlay ink.
                            float yy=top+(h+6)*s,xx=center*s;
                            using(var arrow=new SolidBrush(Color.FromArgb(255,238,92)))
                                g.FillPolygon(arrow,new[]{new PointF(xx-5*s,yy),new PointF(xx+5*s,yy),new PointF(xx,yy+5*s)});
                        }
                    }
                    using(var shadow=Round(left,top+s,width*s,h*s,h*.42f*s))
                    using(var path=Round(left,top,width*s,h*s,h*.42f*s))
                    using(var dark=new SolidBrush(Color.FromArgb(64,28,21,12)))
                    using(var fill=new SolidBrush(bg))
                    using(var border=new Pen(active?Color.FromArgb(245,255,244,192):Color.FromArgb(126,217,201,149),Math.Max(.7f,.52f*s)))
                    using(var ink=new SolidBrush(fg)) {
                        g.FillPath(dark,shadow);g.FillPath(fill,path);g.DrawPath(border,path);
                        g.DrawString(text,font,ink,new PointF(center*s,(y-.15f)*s),format);
                    }
                }
            }
        }
    }
}

sealed class Finder : Form {
    readonly TextBox field;
    readonly Label count;
    public event Action<string> Changed;
    public event Action<bool> Finished;
    public Finder(Rectangle box,string query) {
        FormBorderStyle=FormBorderStyle.None;
        ShowInTaskbar=false;TopMost=true;
        AutoScaleMode=AutoScaleMode.None;
        StartPosition=FormStartPosition.Manual;
        BackColor=Color.FromArgb(39,49,47);
        ForeColor=Color.FromArgb(255,244,211);
        float s=Math.Max(1,Math.Min(2.5f,box.Height/850f));
        Font=new Font("Microsoft YaHei UI",13*s,FontStyle.Regular,GraphicsUnit.Pixel);
        SetBounds(box.Left+box.Width/2-(int)(196*s),box.Top+(int)(box.Height*.105),
            (int)(392*s),(int)(88*s));
        Controls.Add(new Label{Text="查找物品",AutoSize=true,Location=new Point((int)(14*s),(int)(18*s))});
        field=new TextBox{Text=query,MaxLength=20,ImeMode=ImeMode.On,
            BackColor=Color.FromArgb(250,249,237),ForeColor=Color.FromArgb(39,49,47),
            Font=new Font("Microsoft YaHei UI",16*s,FontStyle.Regular,GraphicsUnit.Pixel),
            Location=new Point((int)(83*s),(int)(12*s)),Width=(int)(206*s)};
        Controls.Add(field);
        count=new Label{AutoSize=true,ForeColor=Color.FromArgb(255,222,97),
            Location=new Point((int)(301*s),(int)(18*s))};
        Controls.Add(count);
        Controls.Add(new Label{Text="仅搜当前画面    Enter  保留高亮    Esc  清除并关闭",
            AutoSize=true,Location=new Point((int)(14*s),(int)(55*s))});
        field.TextChanged+=delegate {if(Changed!=null) Changed(field.Text.Trim());};
        Shown+=delegate {field.Focus();field.SelectAll();};
    }
    public void UpdateCount(string result,string query) {
        count.Text=query==""?"输入名称":Item.Parse(result).FindAll(t=>t.Matches(query)).Count+" 个匹配";
    }
    protected override bool ProcessCmdKey(ref Message msg,Keys key) {
        if(key==Keys.Escape||key==Keys.Enter) {
            if(Finished!=null) Finished(key==Keys.Escape);
            return true;
        }
        if(key==(Keys.Control|Keys.F)) {field.SelectAll();return true;}
        return base.ProcessCmdKey(ref msg,key);
    }
}

// The shell may change the z-order when a fullscreen window is activated.
// Check the actual window, even if the text and position did not change.
static class DisplayLayer {
    const int ExStyle=-20, Topmost=0x8, NoActivate=4, HideWindow=0;
    const uint KeepSize=0x1, KeepFocus=0x10, Show=0x40, KeepOwner=0x200;
    [DllImport("user32")] static extern int GetWindowLongW(IntPtr h,int index);
    [DllImport("user32")] static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32")] static extern bool IsIconic(IntPtr h);
    [DllImport("user32")] static extern bool ShowWindow(IntPtr h,int cmd);
    [DllImport("user32")] static extern IntPtr GetWindow(IntPtr h,uint cmd);

    public static bool InFront(IntPtr h,IntPtr game) {
        if(!IsWindowVisible(h)||IsIconic(h)||(GetWindowLongW(h,ExStyle)&Topmost)==0) return false;
        // GW_HWNDPREV walks toward the top, without changing focus.
        if(game==IntPtr.Zero) return true;
        IntPtr above=h;
        for(int n=0;n<256;n++) {
            above=GetWindow(above,3);
            if(above==IntPtr.Zero) break;
            if(above==game) return false;
        }
        return true;
    }
    public static bool Present(IntPtr h,Point pos,IntPtr game) {
        if(!IsWindowVisible(h)||IsIconic(h)) ShowWindow(h,NoActivate);
        if(!Native.SetWindowPos(h,new IntPtr(-1),pos.X,pos.Y,0,0,KeepSize|KeepFocus|Show|KeepOwner))
            return false;
        return InFront(h,game);
    }
    public static void Hide(IntPtr h) {
        if(IsWindowVisible(h)) ShowWindow(h,HideWindow);
    }
}

// The default Windows sleep quantum can add an entire 15.6 ms to a
// short frame. Use one local one-shot timer, never a global timer change.
sealed class FrameClock : IDisposable {
    [DllImport("kernel32.dll",EntryPoint="CreateWaitableTimerExW",ExactSpelling=true)]
    static extern SafeWaitHandle CreateTimer(IntPtr security,IntPtr name,uint flags,uint access);
    [DllImport("kernel32.dll")]
    static extern bool SetWaitableTimer(SafeWaitHandle timer,ref long due,int period,IntPtr completion,IntPtr state,bool resume);
    [DllImport("kernel32.dll")]
    static extern uint WaitForSingleObject(SafeWaitHandle timer,uint timeout);
    readonly SafeWaitHandle timer;
    public FrameClock() {
        try {timer=CreateTimer(IntPtr.Zero,IntPtr.Zero,2,0x100002);}
        catch(EntryPointNotFoundException) {timer=null;}
    }
    public void Delay(double ms) {
        if(ms<=0) return;
        if(timer!=null && !timer.IsInvalid) {
            long due=-Math.Max(1L,(long)(ms*10000));
            if(SetWaitableTimer(timer,ref due,0,IntPtr.Zero,IntPtr.Zero,false)) {
                WaitForSingleObject(timer,(uint)Math.Ceiling(ms)+10);
                return;
            }
        }
        Thread.Sleep((int)Math.Ceiling(ms));
    }
    public void Dispose() {if(timer!=null) timer.Dispose();}
}

sealed class Overlay : NativeWindow, IDisposable {
    const int FrameReady=0x8000+71;
    const int HostClosed=0x8000+72;
    sealed class Frame {
        public Rectangle Box;
        public string Result;
        public DateTime Time;
    }
    public const string Title="MaaPetit · 物品名浮窗";
    readonly NotifyIcon tray;
    readonly ContextMenuStrip menu;
    readonly System.Windows.Forms.Timer timer;
    readonly ToolStripMenuItem pause,only;
    readonly ToolStripItem status;
    readonly Thread thread;
    readonly IntPtr window;
    readonly Surface surface=new Surface();
    volatile bool stop,paused,editing,clearRequested,warning;
    Finder finder;
    Frame frozen;
    IntPtr game;
    bool registered;
    string query="",lastQuery="";
    DateTime lastBuild;
    volatile Frame latest;
    volatile string error,ready;
    string last="";
    bool shown,placementFailed;
    DateTime nextLayerCheck;
    Point layerPosition;
    int lastIndex=-1;
    List<Item> painted;
    Rectangle lastBox;
    public Overlay(string root) {
        CreateHandle(new CreateParams {
            Caption=Title,Style=unchecked((int)0x80000000),
            // WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_TOPMOST
            ExStyle=0x80000 | 0x8000000 | 0x80 | 0x20 | 0x8
        });
        window=Handle;
        bool hk=Native.RegisterHotKey(Handle,1,0x4003,(int)Keys.N);
        bool hh=Native.RegisterHotKey(Handle,2,0x4003,(int)Keys.H);
        menu=new ContextMenuStrip();
        status=menu.Items.Add("正在载入图标…");status.Enabled=false;
        pause=new ToolStripMenuItem("暂停显示"+(hk?"     Ctrl+Alt+N":""));
        only=new ToolStripMenuItem("只看指向的物品"+(hh?"     Ctrl+Alt+H":""));
        pause.Click+=delegate {Toggle(1);};
        only.Click+=delegate {Toggle(2);};
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add(pause);
        menu.Items.Add(only);
        menu.Items.Add("岛建查找      Ctrl+F").Enabled=false;
        menu.Items.Add("清空图鉴记忆…",null,delegate {ClearCollection();});
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("退出物品名",null,delegate {Application.ExitThread();});
        tray=new NotifyIcon{Text=Title,Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath),ContextMenuStrip=menu,Visible=true};
        tray.DoubleClick+=delegate {Toggle(1);};
        timer=new System.Windows.Forms.Timer{Interval=24};
        timer.Tick+=delegate {Refresh();};
        timer.Start();
        thread=new Thread(delegate(){Loop(root);}) {IsBackground=true,Name="Read inventory"};
        thread.Start();
        // The MaaPetit task owns the write end. EOF or a stop request closes
        // this UI even when the agent exits unexpectedly.
        new Thread(delegate() {
            try {Console.OpenStandardInput().ReadByte();}
            catch(IOException) {}
            finally {Native.PostMessage(window,HostClosed,IntPtr.Zero,IntPtr.Zero);}
        }) {IsBackground=true,Name="Task lifetime"}.Start();
    }
    void Loop(string root) {
        try {
            using(var clock=new FrameClock())
            using(var reader=new Reader(root,false,surface)) {
                ready=reader.Count;
                string previous="-";
                int still=0;
                while(!stop) {
                    if(clearRequested) {
                        clearRequested=false;
                        warning=!reader.ClearCollection();
                        latest=null;
                    }
                    if(editing) {Thread.Sleep(30);continue;}
                    Rectangle box=paused?Rectangle.Empty:Native.Game();
                    if(box.IsEmpty) {latest=null;reader.Reset();previous="-";still=0;Thread.Sleep(100);continue;}
                    var tick=Stopwatch.StartNew();
                    string line;
                    try {line=reader.Read(box,null);}
                    catch(System.ComponentModel.Win32Exception) {latest=null;reader.Reset();Thread.Sleep(150);continue;}
                    warning=reader.Warning;
                    bool valid=!paused&&box==Native.Game();
                    latest=valid?new Frame{Box=box,Result=line,Time=DateTime.UtcNow}:null;
                    if(!valid) reader.Reset();
                    still=valid&&line==previous?Math.Min(8,still+1):0;
                    if(still==0) Native.PostMessage(window,FrameReady,IntPtr.Zero,IntPtr.Zero);
                    previous=line;
                    // The interval includes capture and matching. Never queue
                    // earlier frames while a new grid is being recognized.
                    int cadence=(line=="-" || line[0]=='G')?(still==0?15:95):still>=6?25:10;
                    clock.Delay(cadence-tick.Elapsed.TotalMilliseconds);
                }
            }
        } catch(Exception ex) {error=ex.Message;}
    }
    void RegisterSearch(bool enabled) {
        if(enabled==registered) return;
        if(enabled) registered=Native.RegisterHotKey(Handle,3,0x4002,(int)Keys.F);
        else {Native.UnregisterHotKey(Handle,3);registered=false;}
    }
    void BeginSearch() {
        Frame f=latest;
        if(paused || finder!=null || f==null || f.Box!=Native.Game() ||
           (f.Result[0]!='S' && f.Result[0]!='E')) return;
        RegisterSearch(false);
        editing=true;
        frozen=f;
        game=Native.GetForegroundWindow();
        finder=new Finder(f.Box,query);
        finder.Changed+=delegate(string value) {query=value;Refresh();};
        finder.Finished+=delegate(bool clear) {EndSearch(clear,true);};
        finder.UpdateCount(f.Result,query);
        finder.Show();
        finder.Activate();
        Native.SetForegroundWindow(finder.Handle);
    }
    void EndSearch(bool clear,bool focus) {
        if(clear) query="";
        Finder open=finder;
        finder=null;
        if(open==null) return;
        if(focus) Native.SetForegroundWindow(game);
        open.Dispose();
        editing=false;
        frozen=null;
        latest=null;
        Hide();
    }
    void ClearCollection() {
        if(MessageBox.Show("清空此 MaaPetit 数据目录下的物品数量记录？\n之后会重新记忆看到的物品。",
            Title,MessageBoxButtons.YesNo,MessageBoxIcon.Question,MessageBoxDefaultButton.Button2)==DialogResult.Yes)
            clearRequested=true;
    }
    void Toggle(int id) {
        if(id==3) {BeginSearch();return;}
        if(id==1) {EndSearch(true,false);RegisterSearch(false);}
        if(id==1) {
            paused=!paused;
            pause.Checked=paused;
            pause.Text=pause.Text.Replace(paused?"暂停显示":"恢复显示",paused?"恢复显示":"暂停显示");
            latest=null;
            tray.Text=Title+(paused?"（已暂停）":"");
        } else if(id==2) only.Checked=!only.Checked;
        Hide();
    }
    protected override void WndProc(ref Message m) {
        if(m.Msg==FrameReady) {if(!stop) Refresh();return;}
        if(m.Msg==HostClosed) {Application.ExitThread();return;}
        if(m.Msg==0x312) {Toggle(m.WParam.ToInt32());return;}
        if(m.Msg==0x84) {m.Result=new IntPtr(-1);return;}
        if(m.Msg==0x21) {m.Result=new IntPtr(3);return;}
        if(m.Msg==0x10) {Application.ExitThread();return;}
        base.WndProc(ref m);
    }
    void Hide() {
        if(shown) DisplayLayer.Hide(Handle);
        shown=false;
        last="";
        painted=null;
    }
    void CheckLayer(bool force,bool typing) {
        DateTime now=DateTime.UtcNow;
        if(!force && now<nextLayerCheck) return;
        nextLayerCheck=now.AddMilliseconds(250);
        IntPtr target=typing?IntPtr.Zero:Native.GetForegroundWindow();
        if(!typing && Native.Game().IsEmpty) {Hide();return;}
        if(force || !DisplayLayer.InFront(Handle,target))
            placementFailed=!DisplayLayer.Present(Handle,layerPosition,target);
        else placementFailed=false;
    }
    void Refresh() {
        if(error!=null) {
            timer.Stop();Hide();
            MessageBox.Show(error,Title,MessageBoxButtons.OK,MessageBoxIcon.Warning);
            Application.ExitThread();return;
        }
        if(ready!=null&&status.Text.StartsWith("正在")) {
            status.Text="已载入 "+ready+" 个图标";
            tray.ShowBalloonTip(3000,Title,"打开建设或背包即可。岛建中按 Ctrl+F 查找，格连商店会提示已记录的物品数量。",ToolTipIcon.Info);
        }
        if(ready!=null) {
            string message=placementFailed?"浮窗未能置顶，请试无边框窗口":warning?"图鉴读写或文字识别异常":"已载入 "+ready+" 个图标";
            if(status.Text!=message) status.Text=message;
        }
        bool typing=finder!=null;
        if(typing && (!finder.IsHandleCreated || Native.GetForegroundWindow()!=finder.Handle)) {
            EndSearch(Native.GetForegroundWindow()!=game,false);
            return;
        }
        Frame f=typing?frozen:latest;
        bool valid=!paused && f!=null && (typing ||
            ((DateTime.UtcNow-f.Time).TotalMilliseconds<=300 && f.Box==Native.Game()));
        bool building=valid && (f.Result[0]=='S'||f.Result[0]=='E');
        RegisterSearch(!typing && building);
        if(building) lastBuild=DateTime.UtcNow;
        else if((DateTime.UtcNow-lastBuild).TotalMilliseconds>550 || (valid && f.Result[0]!='-')) query="";
        if(!valid || (f.Result.Length<=1 && !(building && query!=""))) {Hide();return;}
        if(typing) finder.UpdateCount(f.Result,query);
        var items=Item.Parse(f.Result);
        var cursor=Cursor.Position;
        double scale=f.Box.Height/720.0;
        int hover=-1;
        double radius=f.Result[0]=='B'?31:41;
        for(int i=0;i<items.Count;i++) {
            if(Math.Abs((cursor.X-f.Box.Left)/scale-items[i].X)<radius && Math.Abs((cursor.Y-f.Box.Top)/scale-items[i].Y)<radius) {hover=i;break;}
        }
        if(f.Result[0]=='G') hover=-1;
        bool single=only.Checked && f.Result[0]!='G' && !(building && query!="");
        if(single&&hover<0) {Hide();return;}
        if(f.Result==last&&f.Box==lastBox&&lastIndex==hover&&lastQuery==query) {
            CheckLayer(false,typing);
            return;
        }
        var region=Paint.Region(f.Box,f.Result[0],building && query!="");
        Point delta;
        if(shown && building && !single && last.Length>0 && last[0]==f.Result[0] &&
            query=="" && lastQuery=="" && lastBox==f.Box && lastIndex==hover &&
            Item.Translation(painted,items,f.Result[0],out delta)) {
            Point target=new Point(region.Left+(int)Math.Round(delta.X*scale),
                                   region.Top+(int)Math.Round(delta.Y*scale));
            // SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE
            if(target==layerPosition || Native.SetWindowPos(Handle,IntPtr.Zero,target.X,target.Y,0,0,0x15)) {
                layerPosition=target;
                last=f.Result;
                CheckLayer(false,typing);
                return;
            }
        }
        painted=items;
        lastQuery=query;
        var origin=Point.Empty;var pos=region.Location;var sz=region.Size;
        var blend=new Native.Blend{alpha=255,format=1};
        lock(surface) {
            // Always clear and repaint under this lock before publishing.
            Paint.Render(surface,f.Box,region,f.Result,hover,single,query);
            if(!Native.UpdateLayeredWindow(Handle,IntPtr.Zero,ref pos,ref sz,surface.DC,ref origin,0,ref blend,2)) {
                placementFailed=true;Hide();return;
            }
            Native.GdiFlush();
        }
        bool restore=!shown || f.Box!=lastBox;
        shown=true;last=f.Result;lastBox=f.Box;lastIndex=hover;layerPosition=pos;
        CheckLayer(restore,typing);
    }
    public void Dispose() {
        timer.Stop();stop=true;
        EndSearch(true,false);RegisterSearch(false);
        Hide();
        Native.UnregisterHotKey(Handle,1);Native.UnregisterHotKey(Handle,2);
        tray.Visible=false;tray.Dispose();menu.Dispose();timer.Dispose();
        thread.Join(1900);
        lock(surface) surface.Dispose();
        DestroyHandle();
    }
}

static class Program {
    public static string Here=AppDomain.CurrentDomain.BaseDirectory;
    static string FindHome() {
        string home=Path.GetFullPath(Path.Combine(Here,".."));
        if(File.Exists(Path.Combine(home,"python","python.exe")) &&
           File.Exists(Path.Combine(home,"resource","data","cuisine_ingredient_icons.npz"))) return home;
        throw new Exception("找不到 MaaPetit 的运行环境，请检查安装目录。");
    }
    // Offline test uses the same region selection, Python pipe and text renderer.
    static void Preview(string home,string[] args) {
        using(var reader=new Reader(home,true))
        using(var sample=new Bitmap(args[1])) {
            var box=new Rectangle(0,0,sample.Width,sample.Height);
            var result=reader.Read(box,sample);
            if(result.Length<=1) {File.WriteAllText(args[2]+".txt",result);throw new Exception("未识别到可显示的物品");}
            var region=Paint.Region(box,result[0],args.Length==4);
            using(var surface=new Surface())
            using(var preview=sample.Clone(region,PixelFormat.Format32bppArgb)) {
                Paint.Render(surface,box,region,result,-1,false,args.Length==4?args[3]:"");
                var labels=surface.Image;
                using(var g=Graphics.FromImage(preview)) g.DrawImageUnscaled(labels,0,0);
                // Clip to inventory only. Do not export bottom-of-screen account text.
                int bottom=(int)(box.Height*700/720.0);
                var area=new Rectangle(0,0,preview.Width,Math.Min(preview.Height,bottom-region.Top));
                using(var cropped=preview.Clone(area,PixelFormat.Format32bppArgb))
                    cropped.Save(args[2],ImageFormat.Png);
                using(var g=Graphics.FromImage(sample)) g.DrawImageUnscaled(labels,region.Location);
                string next=reader.Read(box,sample);
                File.WriteAllLines(args[2]+".txt",new[]{result,next},Encoding.UTF8);
                if(Environment.GetEnvironmentVariable("LABELS_VERIFY")=="1" && result[0]!='G') {
                    Thread.Sleep(145);
                    reader.Read(box,sample);
                    Thread.Sleep(145);
                    reader.Read(box,sample);
                    File.WriteAllText(args[2]+".json",reader.PreviewCounts(),new UTF8Encoding(false));
                }
            }
        }
    }
    [STAThread] public static int Main(string[] args) {
        try {
            try {Native.SetProcessDpiAwarenessContext(new IntPtr(-4));} catch(EntryPointNotFoundException) {Native.SetProcessDPIAware();}
            Application.EnableVisualStyles();
            string home=FindHome();
            if((args.Length==3||args.Length==4)&&args[0]=="--preview") {Preview(home,args);return 0;}
            if(args.Length!=1||args[0]!="--maa") throw new Exception("请从 MaaPetit 的实验性任务中启动物品名浮窗。");
            bool first;
            using(var instance=new Mutex(true,@"Local\MaaPetit-ItemLabels-1",out first)) {
                if(!first) {
                    return 3;
                }
                using(var app=new Overlay(home)) Application.Run();
            }
            return 0;
        } catch(Exception ex) {
            if(args.Length>0) Console.Error.WriteLine(ex.ToString());
            else MessageBox.Show(ex.Message,Overlay.Title,MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
