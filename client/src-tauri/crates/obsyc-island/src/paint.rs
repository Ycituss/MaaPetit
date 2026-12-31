//! Direct2D renderer for the Windows business and debug islands.
//! Layout uses the same 484 CSS pixel grid at every monitor DPI.
use crate::Capsule;
use windows::{
    core::{w, Result},
    Win32::{
        Foundation::{E_INVALIDARG, RPC_E_CHANGED_MODE},
        Graphics::{
            Direct2D::{Common::*, *},
            DirectWrite::*,
            Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM,
            Imaging::*,
        },
        System::Com::*,
    },
};

fn color(rgb: u32, a: f32) -> D2D1_COLOR_F {
    let channel = |shift: u32| ((rgb >> shift) & 255) as f32 / 255.;
    D2D1_COLOR_F {
        r: channel(16),
        g: channel(8),
        b: channel(0),
        a,
    }
}
fn rect(x: f32, y: f32, width: f32, height: f32) -> D2D_RECT_F {
    D2D_RECT_F {
        left: x,
        top: y,
        right: x + width,
        bottom: y + height,
    }
}

fn gradient(
    target: &ID2D1RenderTarget,
    area: D2D_RECT_F,
    from: u32,
    to: u32,
    vertical: bool,
) -> Result<()> {
    let mut axis = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default();
    axis.startPoint.X = area.left;
    axis.startPoint.Y = area.top;
    axis.endPoint.X = if vertical { area.left } else { area.right };
    axis.endPoint.Y = if vertical { area.bottom } else { area.top };
    let radius = if vertical {
        6_f32.min((area.bottom - area.top) / 2.)
    } else {
        2.5
    };
    // SAFETY: target and brushes belong to this paint pass. The square base
    // shares the same gradient axis as the rounded top of each column.
    unsafe {
        let stops = target.CreateGradientStopCollection(
            &[
                D2D1_GRADIENT_STOP {
                    position: 0.,
                    color: color(from, 1.),
                },
                D2D1_GRADIENT_STOP {
                    position: 1.,
                    color: color(to, 1.),
                },
            ],
            D2D1_GAMMA_2_2,
            D2D1_EXTEND_MODE_CLAMP,
        )?;
        let fill = target.CreateLinearGradientBrush(&axis, None, &stops)?;
        target.FillRoundedRectangle(
            &D2D1_ROUNDED_RECT {
                rect: area,
                radiusX: radius,
                radiusY: radius,
            },
            &fill,
        );
        if vertical {
            target.FillRectangle(
                &D2D_RECT_F {
                    top: area.bottom - radius,
                    ..area
                },
                &fill,
            );
        }
    }
    Ok(())
}

fn fill_linear_rect(
    target: &ID2D1RenderTarget,
    area: D2D_RECT_F,
    radius: f32,
    stops: &[(f32, D2D1_COLOR_F)],
    vertical: bool,
) -> Result<()> {
    let mut axis = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default();
    axis.startPoint.X = area.left;
    axis.startPoint.Y = area.top;
    axis.endPoint.X = if vertical { area.left } else { area.right };
    axis.endPoint.Y = if vertical { area.bottom } else { area.top };
    let d2d_stops: Vec<D2D1_GRADIENT_STOP> = stops
        .iter()
        .map(|&(position, color)| D2D1_GRADIENT_STOP { position, color })
        .collect();
    unsafe {
        let collection = target.CreateGradientStopCollection(
            &d2d_stops,
            D2D1_GAMMA_2_2,
            D2D1_EXTEND_MODE_CLAMP,
        )?;
        let brush = target.CreateLinearGradientBrush(&axis, None, &collection)?;
        target.FillRoundedRectangle(
            &D2D1_ROUNDED_RECT {
                rect: area,
                radiusX: radius,
                radiusY: radius,
            },
            &brush,
        );
    }
    Ok(())
}

fn draw_linear_border(
    target: &ID2D1RenderTarget,
    area: D2D_RECT_F,
    radius: f32,
    stops: &[(f32, D2D1_COLOR_F)],
    stroke_width: f32,
) -> Result<()> {
    let mut axis = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default();
    axis.startPoint.X = area.left;
    axis.startPoint.Y = area.top;
    axis.endPoint.X = area.right;
    axis.endPoint.Y = area.bottom;
    let d2d_stops: Vec<D2D1_GRADIENT_STOP> = stops
        .iter()
        .map(|&(position, color)| D2D1_GRADIENT_STOP { position, color })
        .collect();
    unsafe {
        let collection = target.CreateGradientStopCollection(
            &d2d_stops,
            D2D1_GAMMA_2_2,
            D2D1_EXTEND_MODE_CLAMP,
        )?;
        let brush = target.CreateLinearGradientBrush(&axis, None, &collection)?;
        target.DrawRoundedRectangle(
            &D2D1_ROUNDED_RECT {
                rect: area,
                radiusX: radius,
                radiusY: radius,
            },
            &brush,
            stroke_width,
            None,
        );
    }
    Ok(())
}

fn fill_radial_glow(
    target: &ID2D1RenderTarget,
    clip_rect: D2D_RECT_F,
    clip_radius: f32,
    center: (f32, f32),
    radius: (f32, f32),
    inner: D2D1_COLOR_F,
    outer: D2D1_COLOR_F,
) -> Result<()> {
    let mut props = D2D1_RADIAL_GRADIENT_BRUSH_PROPERTIES {
        radiusX: radius.0.max(1.),
        radiusY: radius.1.max(1.),
        ..Default::default()
    };
    props.center.X = center.0;
    props.center.Y = center.1;
    unsafe {
        let stops = target.CreateGradientStopCollection(
            &[
                D2D1_GRADIENT_STOP {
                    position: 0.,
                    color: inner,
                },
                D2D1_GRADIENT_STOP {
                    position: 1.,
                    color: outer,
                },
            ],
            D2D1_GAMMA_2_2,
            D2D1_EXTEND_MODE_CLAMP,
        )?;
        let brush = target.CreateRadialGradientBrush(&props, None, &stops)?;
        target.FillRoundedRectangle(
            &D2D1_ROUNDED_RECT {
                rect: clip_rect,
                radiusX: clip_radius,
                radiusY: clip_radius,
            },
            &brush,
        );
    }
    Ok(())
}

/// OPPO ColorOS 17-inspired fluid-light progress bar ("凝光流光进度条"):
/// recessed glass track + ambient diffused glow + 3-stop fluid gradient +
/// sweeping specular shimmer wave + luminous leading starlight orb.
#[allow(clippy::too_many_arguments)]
fn draw_fluid_progress(
    target: &ID2D1RenderTarget,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    progress: f32,
    shimmer: f32,
    accent: u32,
    danger: bool,
    light: bool,
) -> Result<()> {
    let r = h * 0.5;
    let track = rect(x, y, w, h);
    // 1. Soft recessed frosted glass track
    fill_linear_rect(
        target,
        track,
        r,
        &[
            (0., color(if light { 0x64748b } else { 0xffffff }, if light { 0.14 } else { 0.08 })),
            (1., color(if light { 0x94a3b8 } else { 0xffffff }, if light { 0.10 } else { 0.12 })),
        ],
        false,
    )?;

    let pct = progress.clamp(0., 1.);
    if pct <= 0. {
        return Ok(());
    }
    let fill_w = (w * pct).max(h + 2.).min(w);
    let fill = rect(x, y, fill_w, h);

    // Harmonized 3-stop ColorOS fluid-light palette per accent hue
    let (c_start, c_mid, c_tip, glow_rgb) = if danger {
        (0xe11d48, 0xfb7185, 0xfde047, 0xfb7185)
    } else {
        match accent {
            0x2dd4bf | 0x22d3ee => (0x0d9488, 0x2dd4bf, 0x99f6e4, 0x2dd4bf),
            0x34d399 | 0x10b981 => (0x059669, 0x34d399, 0xa7f3d0, 0x34d399),
            0xa78bfa | 0xc084fc => (0x7c3aed, 0xc084fc, 0xf5d0fe, 0xc084fc),
            0xfbbf24 | 0xf59e0b => (0xd97706, 0xfbbf24, 0xfef08a, 0xfbbf24),
            0xfb7185 | 0xf43f5e => (0xe11d48, 0xfb7185, 0xfda4af, 0xfb7185),
            _ => (0x0284c7, 0x38bdf8, 0xbae6fd, 0x38bdf8),
        }
    };

    // 2. Ambient diffused bloom beneath and around the active fill ("凝光弥散")
    let glow_alpha = if light { 0.24 } else { 0.34 };
    fill_radial_glow(
        target,
        rect(x - 4., y - 6., fill_w + 14., h + 10.),
        6.,
        (x + fill_w * 0.72, y + r),
        ((fill_w * 0.58).max(24.), 8.5),
        color(glow_rgb, glow_alpha),
        color(glow_rgb, 0.),
    )?;

    // 3. Multi-stop luminous fluid gradient bar
    fill_linear_rect(
        target,
        fill,
        r,
        &[
            (0., color(c_start, 0.94)),
            (0.62, color(c_mid, 1.)),
            (1., color(c_tip, 1.)),
        ],
        false,
    )?;

    unsafe {
        target.PushAxisAlignedClip(&fill, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
    }
    // 4. Sweeping specular shimmer light wave ("流光追随") clipped inside active fill
    let shimmer_result = if shimmer > 0. {
        let band_w = (fill_w * 0.42).clamp(38., 84.);
        let phase = shimmer.clamp(0., 1.);
        let sweep_x = x - band_w + (fill_w + band_w * 1.35) * phase;
        fill_linear_rect(
            target,
            rect(sweep_x, y, band_w, h),
            r,
            &[
                (0., color(0xffffff, 0.)),
                (0.32, color(c_tip, 0.42)),
                (0.50, color(0xffffff, if light { 0.88 } else { 0.94 })),
                (0.68, color(c_tip, 0.42)),
                (1., color(0xffffff, 0.)),
            ],
            false,
        )
    } else {
        Ok(())
    };
    // 5. Crisp top 1px glass specular sheen along filled track
    let sheen_result = fill_linear_rect(
        target,
        rect(x + 1., y, (fill_w - 2.).max(1.), 1.1),
        0.55,
        &[
            (0., color(0xffffff, 0.14)),
            (0.5, color(0xffffff, 0.42)),
            (1., color(0xffffff, 0.58)),
        ],
        false,
    );
    unsafe {
        target.PopAxisAlignedClip();
    }
    shimmer_result?;
    sheen_result?;

    // 6. Luminous leading starlight orb ("凝光端头") at the active tip
    let tip_x = (x + fill_w - 1.).min(x + w - 1.);
    let tip_y = y + r;
    fill_radial_glow(
        target,
        rect(tip_x - 14., tip_y - 7., 28., 14.),
        7.,
        (tip_x, tip_y),
        (13., 6.5),
        color(glow_rgb, if light { 0.45 } else { 0.62 }),
        color(glow_rgb, 0.),
    )?;
    fill_radial_glow(
        target,
        rect(tip_x - 6., tip_y - 4.5, 12., 9.),
        4.5,
        (tip_x, tip_y),
        (5.5, 4.0),
        color(c_tip, 0.92),
        color(c_tip, 0.),
    )?;
    fill_radial_glow(
        target,
        rect(tip_x - 2.4, tip_y - 2.4, 4.8, 4.8),
        2.4,
        (tip_x, tip_y),
        (2.2, 2.2),
        color(0xffffff, 0.98),
        color(c_tip, 0.2),
    )?;
    Ok(())
}

macro_rules! d2d_point {
    ($x:expr, $y:expr) => {{
        let mut p = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default().startPoint;
        p.X = $x;
        p.Y = $y;
        p
    }};
}

/// Decodes PNG/JPEG creature icon bytes into a compact 32-bit premultiplied BGRA bitmap
/// scaled proportionally to fit `max_side × max_side` using Windows WIC.
pub fn decode_icon_bytes(bytes: &[u8], max_side: u32) -> Option<crate::IconBitmap> {
    if bytes.is_empty() || bytes.len() > 2_800_000 {
        return None;
    }
    let limit = max_side.clamp(8, 128);
    unsafe {
        let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
        let _apt = if hr == RPC_E_CHANGED_MODE {
            None
        } else {
            hr.ok().ok()?;
            Some(Apartment)
        };
        (|| {
            let wic: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).ok()?;
            let stream = wic.CreateStream().ok()?;
            stream.InitializeFromMemory(bytes).ok()?;
            let decoder = wic
                .CreateDecoderFromStream(&stream, std::ptr::null(), WICDecodeMetadataCacheOnDemand)
                .ok()?;
            let frame = decoder.GetFrame(0).ok()?;
            let mut src_w = 0u32;
            let mut src_h = 0u32;
            frame.GetSize(&mut src_w, &mut src_h).ok()?;
            if src_w == 0 || src_h == 0 || src_w > 4096 || src_h > 4096 {
                return None;
            }
            let (dst_w, dst_h) = if src_w > limit || src_h > limit {
                let scale = (limit as f32 / src_w as f32).min(limit as f32 / src_h as f32);
                (
                    ((src_w as f32 * scale).round() as u32).max(1),
                    ((src_h as f32 * scale).round() as u32).max(1),
                )
            } else {
                (src_w, src_h)
            };
            let scaler = wic.CreateBitmapScaler().ok()?;
            scaler
                .Initialize(&frame, dst_w, dst_h, WICBitmapInterpolationModeFant)
                .ok()?;
            let converter = wic.CreateFormatConverter().ok()?;
            converter
                .Initialize(
                    &scaler,
                    &GUID_WICPixelFormat32bppPBGRA,
                    WICBitmapDitherTypeNone,
                    None,
                    0.0,
                    WICBitmapPaletteTypeMedianCut,
                )
                .ok()?;
            let stride = dst_w.checked_mul(4)?;
            let total = stride.checked_mul(dst_h)? as usize;
            let mut pixels = vec![0u8; total];
            converter
                .CopyPixels(std::ptr::null(), stride, &mut pixels)
                .ok()?;
            Some(crate::IconBitmap {
                width: dst_w,
                height: dst_h,
                pixels,
            })
        })()
    }
}

fn make_dash_style(d2d: &ID2D1Factory, dashes: &[f32]) -> Result<ID2D1StrokeStyle> {
    let props = D2D1_STROKE_STYLE_PROPERTIES {
        startCap: D2D1_CAP_STYLE_ROUND,
        endCap: D2D1_CAP_STYLE_ROUND,
        dashCap: D2D1_CAP_STYLE_ROUND,
        lineJoin: D2D1_LINE_JOIN_ROUND,
        miterLimit: 4.0,
        dashStyle: D2D1_DASH_STYLE_CUSTOM,
        dashOffset: 0.0,
    };
    unsafe { d2d.CreateStrokeStyle(&props, Some(dashes)) }
}

fn make_round_stroke_style(d2d: &ID2D1Factory) -> Result<ID2D1StrokeStyle> {
    let props = D2D1_STROKE_STYLE_PROPERTIES {
        startCap: D2D1_CAP_STYLE_ROUND,
        endCap: D2D1_CAP_STYLE_ROUND,
        dashCap: D2D1_CAP_STYLE_ROUND,
        lineJoin: D2D1_LINE_JOIN_ROUND,
        miterLimit: 4.0,
        dashStyle: D2D1_DASH_STYLE_SOLID,
        dashOffset: 0.0,
    };
    unsafe { d2d.CreateStrokeStyle(&props, None) }
}

fn build_smooth_bezier(
    d2d: &ID2D1Factory,
    points: &[(f32, f32)],
    close_baseline: Option<f32>,
) -> Result<ID2D1PathGeometry> {
    unsafe {
        let geom = d2d.CreatePathGeometry()?;
        let sink = geom.Open()?;
        if let Some(&first) = points.first() {
            if let Some(base_y) = close_baseline {
                sink.BeginFigure(d2d_point!(first.0, base_y), D2D1_FIGURE_BEGIN_FILLED);
                sink.AddLine(d2d_point!(first.0, first.1));
            } else {
                sink.BeginFigure(d2d_point!(first.0, first.1), D2D1_FIGURE_BEGIN_HOLLOW);
            }
            for pair in points.windows(2) {
                let p0 = pair[0];
                let p1 = pair[1];
                let mx = (p0.0 + p1.0) * 0.5;
                sink.AddBezier(&D2D1_BEZIER_SEGMENT {
                    point1: d2d_point!(mx, p0.1),
                    point2: d2d_point!(mx, p1.1),
                    point3: d2d_point!(p1.0, p1.1),
                });
            }
            if let Some(base_y) = close_baseline {
                let last = points[points.len() - 1];
                sink.AddLine(d2d_point!(last.0, base_y));
                sink.EndFigure(D2D1_FIGURE_END_CLOSED);
            } else {
                sink.EndFigure(D2D1_FIGURE_END_OPEN);
            }
        }
        sink.Close()?;
        Ok(geom)
    }
}

fn fill_smooth_trend_area(
    target: &ID2D1RenderTarget,
    d2d: &ID2D1Factory,
    points: &[(f32, f32)],
    baseline_y: f32,
    top_y: f32,
    rgb: u32,
    alpha: f32,
) -> Result<()> {
    if points.len() < 2 {
        return Ok(());
    }
    let geom = build_smooth_bezier(d2d, points, Some(baseline_y))?;
    unsafe {
        let axis = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES {
            startPoint: d2d_point!(points[0].0, top_y),
            endPoint: d2d_point!(points[0].0, baseline_y),
        };
        let stops = target.CreateGradientStopCollection(
            &[
                D2D1_GRADIENT_STOP {
                    position: 0.,
                    color: color(rgb, alpha),
                },
                D2D1_GRADIENT_STOP {
                    position: 0.72,
                    color: color(rgb, alpha * 0.25),
                },
                D2D1_GRADIENT_STOP {
                    position: 1.,
                    color: color(rgb, 0.01),
                },
            ],
            D2D1_GAMMA_2_2,
            D2D1_EXTEND_MODE_CLAMP,
        )?;
        let brush = target.CreateLinearGradientBrush(&axis, None, &stops)?;
        target.FillGeometry(&geom, &brush, None);
    }
    Ok(())
}

fn stroke_smooth_trend_line(
    target: &ID2D1RenderTarget,
    d2d: &ID2D1Factory,
    points: &[(f32, f32)],
    rgb: u32,
    alpha: f32,
    stroke_width: f32,
    dash: Option<&[f32]>,
) -> Result<()> {
    if points.len() < 2 {
        return Ok(());
    }
    let geom = build_smooth_bezier(d2d, points, None)?;
    let style = match dash {
        Some(pattern) => make_dash_style(d2d, pattern)?,
        None => make_round_stroke_style(d2d)?,
    };
    unsafe {
        let brush = target.CreateSolidColorBrush(&color(rgb, alpha), None)?;
        target.DrawGeometry(&geom, &brush, stroke_width, &style);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn draw_creature_avatar(
    target: &ID2D1RenderTarget,
    panel: &dyn Fn(D2D_RECT_F, f32, D2D1_COLOR_F, D2D1_COLOR_F),
    line: &LinePainter<'_>,
    solid: &dyn Fn(D2D_RECT_F, f32, u32),
    dst: D2D_RECT_F,
    icon: Option<&crate::IconBitmap>,
    accent_rgb: u32,
    light: bool,
    radiant: bool,
    beach: bool,
) -> Result<()> {
    let w = dst.right - dst.left;
    let h = dst.bottom - dst.top;
    let r = (w * 0.26).clamp(3.0, 5.5);
    if radiant {
        fill_radial_glow(
            target,
            rect(dst.left - 2.5, dst.top - 2.5, w + 5.0, h + 5.0),
            r + 2.0,
            (dst.left + w * 0.5, dst.top + h * 0.5),
            (w * 0.72, h * 0.72),
            color(0xe879f9, if light { 0.34 } else { 0.44 }),
            color(0xe879f9, 0.),
        )?;
    }
    panel(
        dst,
        r,
        color(accent_rgb, if radiant { 0.22 } else if light { 0.13 } else { 0.16 }),
        color(accent_rgb, if radiant { 0.68 } else if light { 0.38 } else { 0.36 }),
    );
    if let Some(bmp) = icon.filter(|b| b.width > 0 && b.height > 0 && b.pixels.len() == (b.width * b.height * 4) as usize) {
        let pad = (w * 0.08).max(1.2);
        let avail_w = (w - pad * 2.).max(4.);
        let avail_h = (h - pad * 2.).max(4.);
        let scale = (avail_w / bmp.width as f32).min(avail_h / bmp.height as f32);
        let dw = bmp.width as f32 * scale;
        let dh = bmp.height as f32 * scale;
        let img_rect = rect(
            dst.left + (w - dw) * 0.5,
            dst.top + (h - dh) * 0.5,
            dw,
            dh,
        );
        unsafe {
            let props = D2D1_BITMAP_PROPERTIES {
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                dpiX: 96.,
                dpiY: 96.,
            };
            let d2d_bmp = target.CreateBitmap(
                D2D_SIZE_U {
                    width: bmp.width,
                    height: bmp.height,
                },
                Some(bmp.pixels.as_ptr().cast()),
                bmp.width * 4,
                &props,
            )?;
            target.DrawBitmap(
                &d2d_bmp,
                Some(&img_rect),
                1.0,
                D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
                None,
            );
        }
    } else {
        // Minimalist creature vector fallback (shell for beachcombing, fish for fishing).
        let cx = dst.left + w * 0.5;
        let cy = dst.top + h * 0.5;
        let s = (w / 18.0).clamp(0.65, 1.25);
        if beach {
            line(
                &[
                    (cx - 4.2 * s, cy + 1.0 * s),
                    (cx - 2.6 * s, cy - 3.2 * s),
                    (cx, cy - 4.2 * s),
                    (cx + 2.6 * s, cy - 3.2 * s),
                    (cx + 4.2 * s, cy + 1.0 * s),
                    (cx, cy + 3.4 * s),
                    (cx - 4.2 * s, cy + 1.0 * s),
                ],
                accent_rgb,
            );
            line(&[(cx, cy - 3.8 * s), (cx, cy + 2.6 * s)], accent_rgb);
        } else {
            line(
                &[
                    (cx - 4.5 * s, cy),
                    (cx - 1.2 * s, cy - 3.0 * s),
                    (cx + 2.2 * s, cy),
                    (cx - 1.2 * s, cy + 3.0 * s),
                    (cx - 4.5 * s, cy),
                ],
                accent_rgb,
            );
            line(
                &[
                    (cx + 2.2 * s, cy),
                    (cx + 4.6 * s, cy - 2.4 * s),
                    (cx + 4.6 * s, cy + 2.4 * s),
                    (cx + 2.2 * s, cy),
                ],
                accent_rgb,
            );
            solid(
                rect(cx - 2.4 * s, cy - 0.9 * s, 1.6 * s, 1.6 * s),
                0.8 * s,
                accent_rgb,
            );
        }
    }
    Ok(())
}

struct Apartment;
impl Drop for Apartment {
    fn drop(&mut self) {
        unsafe { CoUninitialize() }
    }
}

struct PaintFactories {
    // COM interfaces must drop before Apartment calls CoUninitialize().
    wic: IWICImagingFactory,
    d2d: ID2D1Factory,
    write: IDWriteFactory,
    _apartment: Option<Apartment>,
}

impl PaintFactories {
    fn create() -> Result<Self> {
        // All COM objects stay on this thread. Balance both S_OK and S_FALSE;
        // an existing apartment of another type is usable without owning it.
        unsafe {
            let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            let apartment = if hr == RPC_E_CHANGED_MODE {
                None
            } else {
                hr.ok()?;
                Some(Apartment)
            };
            let wic: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
            let d2d: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
            let write: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            Ok(Self {
                wic,
                d2d,
                write,
                _apartment: apartment,
            })
        }
    }
}

thread_local! {
    static FACTORIES: std::cell::RefCell<Option<PaintFactories>> = const { std::cell::RefCell::new(None) };
}

pub fn paint(frame: &Capsule) -> Result<Vec<u8>> {
    let (width, height) = (frame.width, frame.height);
    if !(1..=8192).contains(&width) || !(1..=2048).contains(&height) {
        return Err(E_INVALIDARG.into());
    }
    FACTORIES.with(|slot| {
        let mut cache = slot.borrow_mut();
        if cache.is_none() {
            *cache = Some(PaintFactories::create()?);
        }
        let rendered = {
            let factories = cache.as_ref().expect("paint factories initialized");
            (|| -> Result<Vec<u8>> {
                unsafe {
                    let bitmap = factories.wic.CreateBitmap(
                        width,
                        height,
                        &GUID_WICPixelFormat32bppPBGRA,
                        WICBitmapCacheOnLoad,
                    )?;
                    let dpi = 96. * width as f32 / if frame.compact() { 44. } else { 484. };
                    let target = factories.d2d.CreateWicBitmapRenderTarget(
                        &bitmap,
                        &D2D1_RENDER_TARGET_PROPERTIES {
                            pixelFormat: D2D1_PIXEL_FORMAT {
                                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                            },
                            dpiX: dpi,
                            dpiY: dpi,
                            ..Default::default()
                        },
                    )?;
                    target.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
                    target.BeginDraw();
                    target.Clear(None);
                    let result = header(
                        &target,
                        &factories.d2d,
                        &factories.write,
                        frame,
                        height as f32 * 96. / dpi,
                    );
                    target.EndDraw(None, None)?;
                    result?;
                    drop(target);
                    let mut pixels = vec![0; (4 * width * height) as usize];
                    bitmap.CopyPixels(std::ptr::null(), width * 4, &mut pixels)?;
                    Ok(pixels)
                }
            })()
        };
        if rendered.is_err() {
            *cache = None;
        }
        rendered
    })
}

fn glass(target: &ID2D1RenderTarget, f: &Capsule, h: f32) -> Result<()> {
    let a = f.opacity.clamp(0.45, 0.95);
    let (angle, base, end, edge) = match f.theme.as_str() {
        "light" => (
            25_f32,
            0xf7faff,
            color(0xebf3fd, a * 0.96),
            color(0xffffff, 0.86),
        ),
        "aurora" => (35., 0x141a36, color(0x0c2436, a), color(0xa5b4fc, 0.34)),
        _ => (
            25.,
            0x101828,
            color(0x0b121f, a * 0.97),
            color(0xffffff, 0.22),
        ),
    };
    let edge = if f.danger {
        color(
            if f.theme == "light" {
                0xf43f5e
            } else {
                0xfb7185
            },
            0.78,
        )
    } else {
        edge
    };
    let mut stops = vec![D2D1_GRADIENT_STOP {
        position: 0.,
        color: color(base, a),
    }];
    if f.theme == "aurora" {
        stops.push(D2D1_GRADIENT_STOP {
            position: 0.5,
            color: color(0x1a1438, a * 0.96),
        })
    }
    stops.push(D2D1_GRADIENT_STOP {
        position: 1.,
        color: end,
    });
    let (x, y) = angle.to_radians().sin_cos();
    let length = 242. * x + h * 0.5 * y;
    let mut axis = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default();
    axis.startPoint.X = 242. - length * x;
    axis.startPoint.Y = h * 0.5 - length * y;
    axis.endPoint.X = 242. + length * x;
    axis.endPoint.Y = h * 0.5 + length * y;
    let shell = D2D1_ROUNDED_RECT {
        rect: rect(0.5, 0.5, 483., h - 1.),
        radiusX: 26.,
        radiusY: 26.,
    };
    unsafe {
        let stops =
            target.CreateGradientStopCollection(&stops, D2D1_GAMMA_2_2, D2D1_EXTEND_MODE_CLAMP)?;
        let brush = target.CreateLinearGradientBrush(&axis, None, &stops)?;
        target.FillRoundedRectangle(&shell, &brush);
        if f.panel.is_none() {
            // FishingDynamicIsland.css ::before. Keep the reflections inside the rounded shell.
            let tint = match (f.danger, f.theme.as_str()) {
                (true, _) => 0xfb7185,
                (_, "light") => 0x1899d4,
                (_, "aurora") => 0xa793ff,
                _ => 0x63d3ff,
            };
            let fade = |rgb, alpha| {
                target.CreateGradientStopCollection(
                    &[
                        D2D1_GRADIENT_STOP {
                            position: 0.,
                            color: color(rgb, alpha),
                        },
                        D2D1_GRADIENT_STOP {
                            position: 1.,
                            color: color(rgb, 0.),
                        },
                    ],
                    D2D1_GAMMA_2_2,
                    D2D1_EXTEND_MODE_CLAMP,
                )
            };
            let (sx, sy) = 62_f32.to_radians().sin_cos();
            let span = 484. * sx + h * sy;
            let mut sheen = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default();
            sheen.endPoint.X = span * 0.38 * sx;
            sheen.endPoint.Y = span * 0.38 * sy;
            target.FillRoundedRectangle(
                &shell,
                &target.CreateLinearGradientBrush(&sheen, None, &fade(0xffffff, 1. / 15.)?)?,
            );
            for (x, y, rx, ry, alpha) in [
                (48.4, 1., 175., 90., 0.13),
                (435.6, h - 1., 160., 58., 0.09),
            ] {
                let mut glow = D2D1_RADIAL_GRADIENT_BRUSH_PROPERTIES {
                    radiusX: rx,
                    radiusY: ry,
                    ..Default::default()
                };
                glow.center.X = x;
                glow.center.Y = y;
                target.FillRoundedRectangle(
                    &shell,
                    &target.CreateRadialGradientBrush(&glow, None, &fade(tint, alpha)?)?,
                );
            }
        }
        target.DrawRoundedRectangle(
            &shell,
            &target.CreateSolidColorBrush(&edge, None)?,
            1.,
            None,
        );
        // Subtle ColorOS Fluid Cloud top specular refraction highlight along the upper glass rim
        let rim_alpha = if f.theme == "light" { 0.92 } else { 0.34 };
        let mut rim_axis = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default();
        rim_axis.startPoint.X = 36.;
        rim_axis.startPoint.Y = 1.5;
        rim_axis.endPoint.X = 448.;
        rim_axis.endPoint.Y = 1.5;
        let rim_stops = target.CreateGradientStopCollection(
            &[
                D2D1_GRADIENT_STOP {
                    position: 0.,
                    color: color(0xffffff, 0.),
                },
                D2D1_GRADIENT_STOP {
                    position: 0.25,
                    color: color(0xffffff, rim_alpha * 0.7),
                },
                D2D1_GRADIENT_STOP {
                    position: 0.5,
                    color: color(0xffffff, rim_alpha),
                },
                D2D1_GRADIENT_STOP {
                    position: 0.75,
                    color: color(0xffffff, rim_alpha * 0.7),
                },
                D2D1_GRADIENT_STOP {
                    position: 1.,
                    color: color(0xffffff, 0.),
                },
            ],
            D2D1_GAMMA_2_2,
            D2D1_EXTEND_MODE_CLAMP,
        )?;
        let rim_brush = target.CreateLinearGradientBrush(&rim_axis, None, &rim_stops)?;
        target.FillRectangle(&rect(36., 1.0, 412., 1.1), &rim_brush);
    }
    Ok(())
}

fn header(
    target: &ID2D1RenderTarget,
    d2d: &ID2D1Factory,
    write: &IDWriteFactory,
    f: &Capsule,
    h: f32,
) -> Result<()> {
    if !f.compact() {
        glass(target, f, h)?;
    }
    let light = f.theme == "light";
    let pick = |day, night| if light { day } else { night };
    let ink = pick(0x0f172a, 0xf1f5f9);
    let muted = pick(0x64748b, 0x94a3b8);
    let sky = pick(0x0084d1, 0x74d4ff);
    let green = pick(0x009966, 0x5ee9b5);
    let amber = pick(0xe17100, 0xffd230);
    let brush = unsafe { target.CreateSolidColorBrush(&color(ink, 1.), None)? };
    let panel = |rect, r, fill: D2D1_COLOR_F, edge: D2D1_COLOR_F| unsafe {
        let shape = D2D1_ROUNDED_RECT {
            rect,
            radiusX: r,
            radiusY: r,
        };
        brush.SetColor(&fill);
        target.FillRoundedRectangle(&shape, &brush);
        if edge.a > 0. {
            brush.SetColor(&edge);
            target.DrawRoundedRectangle(&shape, &brush, 1., None);
        }
    };
    let solid = |area, r, rgb| panel(area, r, color(rgb, 1.), color(0, 0.));
    let text_align =
        |s: &str, area: D2D_RECT_F, size, weight, rgb, align: DWRITE_TEXT_ALIGNMENT| -> Result<()> {
            if s.is_empty() {
                return Ok(());
            }
            unsafe {
                let format = write.CreateTextFormat(
                    w!("Microsoft YaHei UI"),
                    None,
                    weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size,
                    w!("zh-CN"),
                )?;
                format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)?;
                format.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP)?;
                let ellipsis = write.CreateEllipsisTrimmingSign(&format)?;
                format.SetTrimming(
                    &DWRITE_TRIMMING {
                        granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                        ..Default::default()
                    },
                    &ellipsis,
                )?;
                format.SetTextAlignment(align)?;
                brush.SetColor(&color(rgb, 1.));
                target.DrawText(
                    &s.encode_utf16().collect::<Vec<_>>(),
                    &format,
                    &area,
                    &brush,
                    D2D1_DRAW_TEXT_OPTIONS_CLIP,
                    DWRITE_MEASURING_MODE_NATURAL,
                );
            }
            Ok(())
        };
    let text = |s: &str, area: D2D_RECT_F, size, weight, rgb, center: bool| -> Result<()> {
        text_align(
            s,
            area,
            size,
            weight,
            rgb,
            if center {
                DWRITE_TEXT_ALIGNMENT_CENTER
            } else {
                DWRITE_TEXT_ALIGNMENT_LEADING
            },
        )
    };
    let text_right = |s: &str, area: D2D_RECT_F, size, weight, rgb| -> Result<()> {
        text_align(s, area, size, weight, rgb, DWRITE_TEXT_ALIGNMENT_TRAILING)
    };
    let line = |points: &[(f32, f32)], rgb| unsafe {
        brush.SetColor(&color(rgb, 1.));
        for pair in points.windows(2) {
            let mut segment = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES::default();
            (segment.startPoint.X, segment.startPoint.Y) = pair[0];
            (segment.endPoint.X, segment.endPoint.Y) = pair[1];
            target.DrawLine(segment.startPoint, segment.endPoint, &brush, 1.35, None);
        }
    };
    let bold = DWRITE_FONT_WEIGHT_BOLD;
    let medium = DWRITE_FONT_WEIGHT_MEDIUM;
    let assist_color = |assist: &crate::ResidentAssist| match assist.status {
        crate::AssistStatus::Enabled => green,
        crate::AssistStatus::Paused => amber,
        crate::AssistStatus::Disabled => muted,
    };
    if f.compact() {
        panel(
            rect(1., 1., 42., 42.),
            21.,
            color(pick(0xf7faff, 0x152236), f.opacity),
            color(muted, 0.28),
        );
        panel(
            rect(14., 14., 16., 16.),
            8.,
            color(f.accent, 1.),
            color(0, 0.),
        );
        if let Some(assist) = &f.resident_assist {
            panel(
                rect(27., 27., 9., 9.),
                4.5,
                color(assist_color(assist), 1.),
                color(pick(0xf7faff, 0x152236), 1.),
            );
        }
        return Ok(());
    }
    let header_height = f.drawer.as_ref().map_or(h, |drawer| drawer.top as f32);
    if let Some(assist) = &f.resident_assist {
        let row_top = header_height - 25.;
        solid(rect(18., row_top + 5., 6., 6.), 3., assist_color(assist));
        text(
            &assist.text,
            rect(30., row_top, 439., 16.),
            11.,
            medium,
            ink,
            false,
        )?;
    }
    if let Some(drawer) = &f.drawer {
        draw_drawer(
            &DrawerPaint {
                target,
                d2d,
                h,
                light,
                pick: &pick,
                panel: &panel,
                solid: &solid,
                line: &line,
                text: &text,
                text_right: &text_right,
                bold,
                medium,
                ink,
                muted,
                sky,
                green,
                amber,
                surface: pick(0xffffff, 0x1e293b),
                border: color(muted, 0.23),
                y: drawer.top as f32,
                fish: !drawer.debug && drawer.controls.len() == 4,
                beach: f.scene == "beachcombing",
            },
            drawer,
            f,
        )?;
    }
    if let Some(panel_kind) = &f.panel {
        let accent = f.accent;
        panel(rect(14., 12., 9., 9.), 4.5, color(accent, 1.), color(0, 0.));
        text(&f.session, rect(31., 5., 306., 23.), 12., bold, ink, false)?;
        if !f.locked {
            line(&[(433., 17.), (433., 12.), (439., 12.), (439., 14.)], muted);
            panel(
                rect(431., 17., 11., 7.),
                2.,
                color(muted, 0.6),
                color(0, 0.),
            );
        }
        if f.locked {
            panel(rect(432., 16., 10., 8.), 2., color(muted, 1.), color(0, 0.));
            line(&[(434., 16.), (434., 12.), (440., 12.), (440., 16.)], muted);
        }
        if f.drawer.is_some() {
            line(&[(453., 18.), (457., 14.), (461., 18.)], muted);
        } else {
            line(&[(453., 14.), (457., 18.), (461., 14.)], muted);
        }
        match panel_kind {
            crate::Panel::Harvest { metrics } => {
                text(
                    &f.status,
                    rect(350., 6., 76., 21.),
                    10.,
                    medium,
                    accent,
                    true,
                )?;
                for (i, (label, value)) in metrics.iter().take(5).enumerate() {
                    let x = 14. + i as f32 * 92.;
                    text(label, rect(x, 32., 88., 16.), 10., medium, muted, false)?;
                    text(
                        value,
                        rect(x, 49., 88., 20.),
                        14.,
                        bold,
                        [accent, ink, 0xc084fc, amber, 0xf472b6][i],
                        false,
                    )?;
                }
            }
            crate::Panel::Debug { rows } => {
                text(
                    &f.detail,
                    rect(16., 27., 452., 20.),
                    11.,
                    medium,
                    muted,
                    false,
                )?;
                text(
                    &f.status,
                    rect(16., 48., 452., 19.),
                    10.,
                    bold,
                    accent,
                    false,
                )?;
                for (i, (entry, issue)) in rows.iter().enumerate() {
                    text(
                        entry,
                        rect(16., 73. + i as f32 * 22., 452., 21.),
                        10.,
                        medium,
                        if *issue { 0xfb7185 } else { ink },
                        false,
                    )?;
                }
            }
        }
        return Ok(());
    }
    let tint = pick(0x0f172a, 0xffffff);
    panel(
        rect(15., 9., 76., 19.),
        9.5,
        color(tint, 0.06),
        color(pick(0xcbd5e1, 0xffffff), if light { 0.8 } else { 0.14 }),
    );
    for (today, label, x) in [(false, "本次", 17.), (true, "今日", 53.)] {
        let area = rect(x, 11., 36., 15.);
        let selected = f.today == today;
        if selected {
            fill_linear_rect(
                target,
                area,
                7.5,
                &[
                    (0., color(pick(0x0284c7, 0x0ea5e9), 1.)),
                    (1., color(pick(0x38bdf8, 0x7dd3fc), 1.)),
                ],
                false,
            )?;
        }
        text(
            label,
            area,
            9.5,
            bold,
            if selected {
                pick(0xffffff, 0x020617)
            } else {
                pick(0x475569, 0xcbd5e1)
            },
            true,
        )?;
    }
    let mut right = 469.;
    for (s, rgb) in [
        (
            &f.delta,
            if f.delta.contains('-') {
                pick(0xbe123c, 0xfda4af)
            } else {
                green
            },
        ),
        (&f.version, pick(0x4338ca, 0xc7d2fe)),
    ] {
        if s.is_empty() {
            continue;
        }
        let w = (s
            .chars()
            .map(|c| if c.is_ascii() { 5.2 } else { 9. })
            .sum::<f32>()
            + 13.)
            .min(104.);
        let area = rect(right - w, 11., w, 15.);
        panel(area, 7.5, color(rgb, 0.14), color(rgb, 0.25));
        text(s, area, 8.5, bold, rgb, true)?;
        right -= w + 6.;
    }
    text(
        &f.session,
        rect(
            (right - 9.5 * f.session.chars().count() as f32).max(98.),
            9.,
            (right - 98.).min(9.5 * f.session.chars().count() as f32 + 1.),
            19.,
        ),
        9.5,
        medium,
        muted,
        true,
    )?;

    let emblem_tint = if f.scene == "beachcombing" {
        pick(0x0d9488, 0x2dd4bf)
    } else {
        sky
    };
    let emblem_rect = rect(15., 34., 32., 32.);
    fill_linear_rect(
        target,
        emblem_rect,
        11.,
        &[
            (0., color(emblem_tint, if light { 0.20 } else { 0.22 })),
            (1., color(sky, if light { 0.08 } else { 0.09 })),
        ],
        true,
    )?;
    fill_radial_glow(
        target,
        emblem_rect,
        11.,
        (31., 44.),
        (18., 16.),
        color(emblem_tint, if light { 0.16 } else { 0.24 }),
        color(emblem_tint, 0.),
    )?;
    panel(emblem_rect, 11., color(0, 0.), color(emblem_tint, 0.42));
    if f.scene == "beachcombing" {
        // Minimalist scallop shell emblem mirroring the fish glyph's crisp line-art style.
        line(
            &[
                (27.5, 55.5),
                (34.5, 55.5),
                (34.0, 53.5),
                (38.0, 50.0),
                (37.0, 46.2),
                (34.0, 44.3),
                (31.0, 43.8),
                (28.0, 44.3),
                (25.0, 46.2),
                (24.0, 50.0),
                (28.0, 53.5),
                (27.5, 55.5),
            ],
            emblem_tint,
        );
        line(&[(31.0, 53.5), (31.0, 44.0)], emblem_tint);
        line(&[(30.2, 53.5), (27.2, 45.2)], emblem_tint);
        line(&[(31.8, 53.5), (34.8, 45.2)], emblem_tint);
    } else {
        line(
            &[
                (27., 50.),
                (30., 47.),
                (33., 46.),
                (36., 47.5),
                (38., 50.),
                (36., 52.5),
                (33., 54.),
                (30., 53.),
                (27., 50.),
                (24., 47.),
                (24., 53.),
                (27., 50.),
            ],
            sky,
        );
        line(&[(33., 46.), (32., 50.), (33., 54.)], sky);
        solid(rect(34.5, 48.5, 1.5, 1.5), 0.75, sky);
    }
    fill_radial_glow(
        target,
        rect(36., 55., 16., 16.),
        8.,
        (44., 63.),
        (7., 7.),
        color(f.accent, 0.45),
        color(f.accent, 0.),
    )?;
    panel(
        rect(40., 59., 8., 8.),
        4.,
        color(f.accent, 1.),
        color(0xffffff, 0.65),
    );
    let lock_x = if f.show_dot { 405. } else { 431. };
    let col = (lock_x - 12. - 55.) / 4.;
    for (i, rgb) in [ink, green, sky, amber].into_iter().enumerate() {
        let x = 55. + col * i as f32;
        text(
            &f.labels[i],
            rect(x, if i == 3 { 36. } else { 34. }, col - 3., 12.),
            9.5,
            medium,
            muted,
            false,
        )?;
        let value = &f.values[i];
        // Place the small unit on the value baseline rather than scaling the whole string.
        let split = match i {
            0 => value.find(|c: char| c.is_alphabetic()),
            1 | 2 => value.find('/'),
            _ => None,
        };
        let (number, unit) = value.split_at(split.unwrap_or(value.len()));
        let number_width = number
            .chars()
            .map(|c| match c {
                '—' => 14.,
                '.' | ',' => 4.,
                _ => 9.,
            })
            .sum::<f32>()
            .min(col - 24.);
        text(
            number,
            rect(
                x,
                if i == 3 { 50. } else { 48. },
                if unit.is_empty() {
                    col - 3.
                } else {
                    number_width + 2.
                },
                17.,
            ),
            if i == 3 { 13.5 } else { 14. },
            DWRITE_FONT_WEIGHT_EXTRA_BOLD,
            rgb,
            false,
        )?;
        if !unit.is_empty() {
            text(
                unit,
                rect(x + number_width + 2., 53., col - number_width - 3., 12.),
                9.5,
                medium,
                rgb,
                false,
            )?;
        }
    }
    let x = lock_x;
    let lock = if f.locked { amber } else { muted };
    if f.locked {
        panel(
            rect(x - 12., 38., 24., 24.),
            8.,
            color(amber, 0.2),
            color(0, 0.),
        )
    }
    panel(
        rect(x - 4.5, 49., 9., 6.),
        1.,
        color(0, 0.),
        color(lock, 1.),
    );
    line(
        &[
            (x - 2.5, 49.),
            (x - 2.5, 46.),
            (x - 1., 44.8),
            (x + 1., 44.8),
            (x + 2.5, 46.),
            (x + 2.5, if f.locked { 49. } else { 46.8 }),
        ],
        lock,
    );
    if f.show_dot {
        panel(
            rect(426., 45., 10., 10.),
            5.,
            color(0, 0.),
            color(muted, 1.),
        );
        solid(rect(429.5, 48.5, 3., 3.), 1.5, muted);
    }
    if f.drawer.is_some() {
        line(&[(453., 52.), (457., 48.), (461., 52.)], muted);
    } else {
        line(&[(453., 48.), (457., 52.), (461., 48.)], muted);
    }
    let y = 72.;
    let bar_h = (header_height - f.assist_height() as f32 - y - 10.).max(24.);
    let has_prog = f.progress > 0.;
    let mid = y + bar_h * 0.5 - if has_prog { 1.8 } else { 0. };
    let status_rect = rect(15., y, 454., bar_h);
    let (bg, border) = if f.danger {
        (color(0xf43f5e, 0.18), color(0xfb7185, 0.65))
    } else if light {
        (color(0xffffff, 0.62), color(muted, 0.24))
    } else {
        (color(0xffffff, 0.055), color(0xffffff, 0.13))
    };
    panel(status_rect, 10., bg, border);
    if f.danger {
        fill_radial_glow(
            target,
            status_rect,
            10.,
            (90., mid),
            (160., 26.),
            color(0xf43f5e, 0.18),
            color(0xf43f5e, 0.),
        )?;
    }
    let badge = (f
        .status
        .chars()
        .map(|c| if c.is_ascii() { 6. } else { 10. })
        .sum::<f32>()
        + 28.)
        .clamp(42., 160.);
    let badge_rect = rect(24., mid - 9., badge, 18.);
    fill_linear_rect(
        target,
        badge_rect,
        9.,
        &[
            (0., color(f.accent, if light { 0.18 } else { 0.20 })),
            (1., color(f.accent, if light { 0.08 } else { 0.10 })),
        ],
        false,
    )?;
    panel(badge_rect, 9., color(0, 0.), color(f.accent, 0.36));
    fill_radial_glow(
        target,
        rect(30., mid - 6., 12., 12.),
        6.,
        (36., mid),
        (5.5, 5.5),
        color(f.accent, 0.45),
        color(f.accent, 0.),
    )?;
    solid(rect(33., mid - 3., 6., 6.), 3., f.accent);
    text(
        &f.status,
        rect(43., mid - 9., badge - 24., 18.),
        10.,
        bold,
        if light && !f.danger { ink } else { f.accent },
        false,
    )?;
    let (detail, meta) = f.detail.rsplit_once("  ").unwrap_or((&f.detail, ""));
    let meta_width = meta
        .chars()
        .map(|c| if c.is_ascii() { 6. } else { 10. })
        .sum::<f32>()
        .min(115.);
    text(
        meta,
        rect(458. - meta_width, mid - 7., meta_width, 14.),
        10.,
        medium,
        muted,
        true,
    )?;
    text(
        detail,
        rect(32. + badge, mid - 10., 418. - badge - meta_width, 20.),
        11.8,
        medium,
        pick(0x334155, 0xe2e8f0),
        false,
    )?;
    if has_prog {
        draw_fluid_progress(
            target,
            23.,
            y + bar_h - 4.6,
            438.,
            3.4,
            f.progress,
            f.shimmer,
            f.accent,
            f.danger,
            light,
        )?;
    }
    Ok(())
}
type LinePainter<'a> = dyn Fn(&[(f32, f32)], u32) + 'a;
type TextPainter<'a> =
    dyn Fn(&str, D2D_RECT_F, f32, DWRITE_FONT_WEIGHT, u32, bool) -> Result<()> + 'a;
type RightTextPainter<'a> =
    dyn Fn(&str, D2D_RECT_F, f32, DWRITE_FONT_WEIGHT, u32) -> Result<()> + 'a;
struct DrawerPaint<'a> {
    target: &'a ID2D1RenderTarget,
    d2d: &'a ID2D1Factory,
    h: f32,
    light: bool,
    pick: &'a dyn Fn(u32, u32) -> u32,
    panel: &'a dyn Fn(D2D_RECT_F, f32, D2D1_COLOR_F, D2D1_COLOR_F),
    solid: &'a dyn Fn(D2D_RECT_F, f32, u32),
    line: &'a LinePainter<'a>,
    text: &'a TextPainter<'a>,
    text_right: &'a RightTextPainter<'a>,
    bold: DWRITE_FONT_WEIGHT,
    medium: DWRITE_FONT_WEIGHT,
    ink: u32,
    muted: u32,
    sky: u32,
    green: u32,
    amber: u32,
    surface: u32,
    border: D2D1_COLOR_F,

    y: f32,
    fish: bool,
    beach: bool,
}
fn draw_strategy(
    ctx: &DrawerPaint<'_>,
    drawer: &crate::Drawer,
    s: &crate::StrategyPanel,
) -> Result<()> {
    let DrawerPaint {
        pick,
        panel,
        line,
        text,
        bold,
        medium,
        ink,
        muted,
        sky,
        y,
        ..
    } = *ctx;
    let teal = pick(0x125e5c, 0x80e8db);
    let chip = |name: &str, area, selected| {
        if selected {
            panel(area, 10., color(sky, 0.11), color(0, 0.));
        }
        text(
            name,
            area,
            9.8,
            bold,
            if selected { sky } else { muted },
            true,
        )
    };
    let width = (360 / s.scopes.len().max(1)).min(96) as f32;
    for (i, name) in s.scopes.iter().enumerate() {
        chip(
            name,
            rect(15. + i as f32 * width, y + 46., width - 2., 23.),
            s.scope == i,
        )?;
    }
    panel(
        rect(382., y + 45., 87., 25.),
        12.,
        color(muted, 0.1),
        color(0, 0.),
    );
    for (i, default_name) in ["效率", "上鱼率"].iter().enumerate() {
        let name = if s.goal_labels[i].is_empty() {
            *default_name
        } else {
            s.goal_labels[i].as_str()
        };
        chip(
            name,
            rect(383. + i as f32 * 43., y + 46., 42., 23.),
            s.goal == i,
        )?;
    }
    panel(
        rect(15., y + 77., 454., 69.),
        14.,
        color(0x14b8a6, 0.09),
        color(0x14b8a6, 0.36),
    );
    let v = y + 88.;
    line(
        &[
            (31., v),
            (38., v),
            (37., v + 5.),
            (34.5, v + 7.),
            (32., v + 5.),
            (31., v),
        ],
        teal,
    );
    line(&[(34.5, v + 7.), (34.5, v + 10.)], teal);
    line(&[(31., v + 10.), (38., v + 10.)], teal);
    line(
        &[(31., v + 1.), (28., v + 1.), (30., v + 4.), (32., v + 4.)],
        teal,
    );
    line(
        &[(38., v + 1.), (41., v + 1.), (39., v + 4.), (37., v + 4.)],
        teal,
    );
    text(
        &s.header[0],
        rect(45., y + 83., 185., 20.),
        10.,
        bold,
        teal,
        false,
    )?;
    text(
        &s.header[1],
        rect(255., y + 83., 204., 20.),
        10.,
        bold,
        teal,
        true,
    )?;
    text(
        &s.header[2],
        rect(28., y + 102., 312., 21.),
        12.,
        bold,
        teal,
        false,
    )?;
    text(
        &s.header[3],
        rect(344., y + 102., 114., 21.),
        12.,
        bold,
        teal,
        true,
    )?;
    text(
        &s.header[4],
        rect(28., y + 122., 428., 18.),
        10.,
        medium,
        teal,
        false,
    )?;
    for (i, name) in s.views.iter().enumerate() {
        chip(
            name,
            rect(15. + 40. * i as f32, y + 153., 38., 22.),
            s.view == i,
        )?;
    }
    {
        text(
            if s.view == 0 {
                "各项最高值 · 含小样本"
            } else {
                "按所选指标排序"
            },
            rect(319., y + 153., 150., 22.),
            10.,
            medium,
            muted,
            true,
        )?;
    }
    panel(
        rect(15., y + 181., 454., 134.),
        13.,
        color(muted, 0.075),
        color(0, 0.),
    );
    if s.rows.is_empty() {
        text(
            "暂无完整记录",
            rect(25., y + 224., 434., 28.),
            11.,
            medium,
            muted,
            true,
        )?;
    }
    for (i, row) in s.rows.iter().enumerate() {
        let top = y + 181. + 26.8 * i as f32;
        if i > 0 {
            panel(
                rect(23., top, 438., 1.),
                0.,
                color(muted, 0.16),
                color(0, 0.),
            );
        }
        text(&row[0], rect(23., top, 34., 26.), 9.5, medium, muted, false)?;
        text(
            &row[1],
            rect(58., top, if s.view == 0 { 276. } else { 214. }, 26.),
            10.,
            bold,
            ink,
            false,
        )?;
        text(
            &row[2],
            rect(
                if s.view == 0 { 335. } else { 273. },
                top,
                if s.view == 0 { 44. } else { 106. },
                26.,
            ),
            9.5,
            medium,
            muted,
            true,
        )?;
        text(&row[3], rect(379., top, 84., 26.), 10., bold, ink, true)?;
    }
    text(
        &s.minimum,
        rect(15., y + 318., 407., 22.),
        9.4,
        medium,
        muted,
        false,
    )?;
    let more_rect = rect(418., y + 320., 48., 17.);
    panel(
        more_rect,
        8.5,
        color(sky, if ctx.light { 0.12 } else { 0.14 }),
        color(sky, 0.30),
    );
    text(&drawer.more, more_rect, 9.2, bold, sky, true)?;

    Ok(())
}
fn draw_versions(
    ctx: &DrawerPaint<'_>,
    drawer: &crate::Drawer,
    versions: &crate::VersionList,
) -> Result<()> {
    let DrawerPaint {
        target,
        h,
        pick,
        panel,
        text,
        bold,
        medium,
        ink,
        muted,
        sky,
        green,
        amber,
        y,
        ..
    } = *ctx;
    let card = |a| (ctx.panel)(a, 13., color(ctx.surface, 0.45), ctx.border);
    text(
        &format!("版本对比 ({}个版本)", versions.count),
        rect(16., y + 42., 210., 23.),
        10.5,
        bold,
        ink,
        false,
    )?;
    let mode_labels: Vec<&str> = if versions.modes.is_empty() {
        crate::data::FISHING_FILTERS.iter().map(|entry| entry.1).collect()
    } else {
        versions.modes.iter().map(String::as_str).collect()
    };
    let step = crate::mode_chip_step(mode_labels.len() as i32) as f32;
    let mode_start = 469. - step * mode_labels.len() as f32;
    for (i, name) in mode_labels.iter().enumerate() {
        let area = rect(mode_start + step * i as f32, y + 45., step - 2., 18.);
        if drawer.mode == i {
            panel(area, 7., color(sky, 0.12), color(sky, 0.18));
        }
        text(
            name,
            area,
            9.5,
            bold,
            if drawer.mode == i { sky } else { muted },
            true,
        )?;
    }
    for (i, v) in versions.cards.iter().enumerate() {
        let top = y + 71. + 76. * i as f32;
        card(rect(15., top, 454., 70.));
        text(
            &v.title,
            rect(26., top + 3., 100., 23.),
            11.,
            bold,
            if v.best { amber } else { sky },
            false,
        )?;
        text(
            &v.summary,
            rect(128., top + 3., 155., 23.),
            10.,
            medium,
            muted,
            false,
        )?;
        text(
            &v.rate,
            rect(284., top + 3., 83., 23.),
            12.,
            bold,
            ink,
            true,
        )?;
        if let Some(delta) = v.delta {
            let rgb = if delta < 0. {
                pick(0xd61b53, 0xff849e)
            } else if delta > 0. {
                green
            } else {
                muted
            };
            let area = rect(375., top + 6., 80., 17.);
            panel(area, 8., color(rgb, 0.12), color(rgb, 0.2));
            text(&format!("{delta:+.1}%"), area, 10., bold, rgb, true)?;
        }
        panel(
            rect(26., top + 30., 430., 6.),
            3.,
            color(muted, 0.18),
            color(0, 0.),
        );
        gradient(
            target,
            rect(26., top + 30., 430. * v.fraction, 6.),
            if v.best { amber } else { sky },
            0x38dbab,
            false,
        )?;
        text(
            &v.detail,
            rect(26., top + 39., if v.best { 358. } else { 428. }, 25.),
            9.4,
            medium,
            ink,
            false,
        )?;
        if v.best {
            text(
                "效率最佳",
                rect(382., top + 39., 74., 25.),
                10.,
                bold,
                amber,
                true,
            )?;
        }
    }
    let more_rect = rect(418., h - 25., 48., 17.);
    panel(
        more_rect,
        8.5,
        color(sky, if ctx.light { 0.12 } else { 0.14 }),
        color(sky, 0.30),
    );
    text(&drawer.more, more_rect, 9.2, bold, sky, true)?;

    Ok(())
}
fn draw_history(
    ctx: &DrawerPaint<'_>,
    drawer: &crate::Drawer,
    history: &crate::History,
) -> Result<()> {
    let DrawerPaint {
        target,
        h,
        pick,
        panel,
        solid,
        text,
        bold,
        medium,
        ink,
        muted,
        sky,
        green,
        amber,
        y,
        ..
    } = *ctx;
    let card = |a: D2D_RECT_F| -> Result<()> {
        fill_linear_rect(
            target,
            a,
            13.,
            &[
                (0., color(ctx.surface, if ctx.light { 0.56 } else { 0.50 })),
                (1., color(ctx.surface, if ctx.light { 0.40 } else { 0.36 })),
            ],
            true,
        )?;
        panel(a, 13., color(0, 0.), ctx.border);
        fill_linear_rect(
            target,
            rect(a.left + 13., a.top + 0.8, (a.right - a.left - 26.).max(20.), 1.0),
            0.5,
            &[
                (0., color(0xffffff, 0.)),
                (0.5, color(0xffffff, if ctx.light { 0.72 } else { 0.16 })),
                (1., color(0xffffff, 0.)),
            ],
            false,
        )?;
        Ok(())
    };
    let purple = pick(0x9333ea, 0xd8b4fe);
    let red = pick(0xd61b53, 0xff849e);
    let tint = |area, rgb| panel(area, 7., color(rgb, 0.12), color(rgb, 0.18));
    text(
        &format!("单次场次对比 ({}场)", history.count),
        rect(16., y + 42., 141., 23.),
        10.5,
        bold,
        ink,
        false,
    )?;
    let extra = h > 555.;
    if !drawer.metrics.is_empty() {
        let extra_rect = rect(160., y + 45., 86., 18.);
        panel(
            extra_rect,
            9.,
            color(if extra { sky } else { muted }, if extra { 0.14 } else { 0.08 }),
            color(if extra { sky } else { muted }, if extra { 0.34 } else { 0.14 }),
        );
        text(
            if extra {
                "收起指标 −"
            } else {
                "更多指标 +"
            },
            extra_rect,
            8.8,
            bold,
            if extra { sky } else { muted },
            true,
        )?;
    }
    let mode_labels: Vec<&str> = if history.modes.is_empty() {
        crate::data::FISHING_FILTERS.iter().map(|entry| entry.1).collect()
    } else {
        history.modes.iter().map(String::as_str).collect()
    };
    let step = crate::mode_chip_step(mode_labels.len() as i32) as f32;
    let mode_start = 469. - step * mode_labels.len() as f32;
    for (i, name) in mode_labels.iter().enumerate() {
        let area = rect(mode_start + step * i as f32, y + 45., step - 2., 18.);
        if history.mode == i {
            tint(area, sky);
        }
        text(
            name,
            area,
            9.5,
            bold,
            if history.mode == i { sky } else { muted },
            true,
        )?;
    }
    card(rect(15., y + 71., 454., 128.))?;
    let rate_unit = if history.unit.is_empty() {
        "条/时"
    } else {
        history.unit.as_str()
    };
    text(
        &format!("近期场次效率 ({rate_unit}) · 点击柱子设为对比项 B"),
        rect(26., y + 76., 300., 20.),
        9.5,
        medium,
        muted,
        false,
    )?;
    if history.average > 0. {
        let avg_rect = rect(362., y + 78., 96., 16.);
        panel(avg_rect, 8., color(amber, 0.14), color(amber, 0.28));
        text(
            &format!("均效 {:.1}/时", history.average),
            avg_rect,
            9.0,
            bold,
            amber,
            true,
        )?;
    }
    let peak = history
        .recent
        .iter()
        .fold(history.average, |m, b| m.max(b.cph));
    let max = (peak * 1.15 / 10.).ceil().max(1.) * 10.;
    let slot = 438. / history.recent.len().max(1) as f32;
    for (i, bar) in history.recent.iter().enumerate() {
        let x = 23. + slot * i as f32;
        let rgb = if bar.key == 0 {
            sky
        } else if bar.selected {
            purple
        } else if bar.cph >= history.average {
            green
        } else {
            muted
        };
        let value = if bar.cph > 0. {
            format!("{:.0}", bar.cph.round())
        } else {
            "—".into()
        };
        text(&value, rect(x, y + 98., slot, 17.), 9., bold, rgb, true)?;
        let raw_height = 65. * bar.cph / max;
        if bar.cph > 0. {
            let height = raw_height.max(5.0);
            let width = (slot * 0.6).min(38.);
            let left = x + (slot - width) / 2.;
            let top = y + 180. - height;
            let bar_rect = rect(left, top, width, height);
            let start = if bar.key == 0 {
                0x4dc8ff
            } else if bar.selected {
                0xe879f9
            } else if bar.cph >= history.average {
                0x34d399
            } else {
                0x94a3b8
            };
            fill_linear_rect(
                target,
                bar_rect,
                5.0_f32.min(height * 0.5),
                &[(0., color(start, 0.96)), (1., color(rgb, 0.82))],
                true,
            )?;
            if bar.key == 0 || bar.selected {
                panel(bar_rect, 5.0_f32.min(height * 0.5), color(0, 0.), color(start, 0.85));
            }
        }
        let label = if bar.key == 0 {
            "本次 A"
        } else if bar.selected {
            "B对比"
        } else {
            &bar.time
        };
        text(label, rect(x, y + 180., slot, 15.), 8.5, bold, rgb, true)?;
    }
    if history.average > 0. {
        for i in 0..73 {
            solid(
                rect(
                    23. + i as f32 * 6.,
                    y + 180. - 65. * history.average / max,
                    3.,
                    1.,
                ),
                0.,
                amber,
            );
        }
    }
    card(rect(15., y + 207., 454., (h - y - 237.).max(80.)))?;
    if drawer.metrics.is_empty() {
        if let Some((label, _)) = drawer.rows.first() {
            text(
                label,
                rect(25., y + 220., 430., 38.),
                11.,
                medium,
                muted,
                true,
            )?;
        }
    }
    for (i, [name, version]) in history.names.iter().take(2).enumerate() {
        let x = 26. + i as f32 * 183.;
        let rgb = if i == 0 { sky } else { purple };
        tint(rect(x, y + 216., 15., 16.), rgb);
        text(
            if i == 0 { "A" } else { "B" },
            rect(x, y + 216., 15., 16.),
            9.,
            bold,
            rgb,
            true,
        )?;
        text(
            name,
            rect(x + 18., y + 214., 69., 20.),
            9.5,
            bold,
            ink,
            false,
        )?;
        if !version.is_empty() {
            tint(rect(x + 88., y + 216., 79., 16.), rgb);
            text(
                version,
                rect(x + 88., y + 216., 79., 16.),
                9.,
                bold,
                rgb,
                true,
            )?;
        }
    }
    if history.best != 0 {
        tint(rect(392., y + 216., 66., 16.), amber);
        text(
            "对比最佳",
            rect(392., y + 216., 66., 16.),
            9.,
            bold,
            amber,
            true,
        )?;
    }
    for (i, m) in drawer
        .metrics
        .iter()
        .take(if extra { 8 } else { 4 })
        .enumerate()
    {
        let cy = y + 251. + i as f32 * 34.5;
        text(
            m.label,
            rect(25., cy - 10., 52., 20.),
            9.5,
            bold,
            muted,
            false,
        )?;
        for j in 0..2 {
            let v = cy - 8. + 16. * j as f32;
            let rgb = if j == 0 { sky } else { purple };
            panel(
                rect(78., v - 2.5, 251., 5.),
                2.5,
                color(muted, 0.20),
                color(0, 0.),
            );
            if m.bars[j] > 0. {
                gradient(
                    target,
                    rect(78., v - 2.5, m.bars[j] * 2.51, 5.),
                    rgb,
                    if j == 0 { 0x56deff } else { 0xe879f9 },
                    false,
                )?;
            }
            text(
                &m.values[j],
                rect(331., v - 8., 65., 16.),
                9.5,
                bold,
                rgb,
                true,
            )?;
        }
        let rgb = if m.improvement > 0. {
            green
        } else if m.improvement < 0. {
            red
        } else {
            muted
        };
        let area = rect(396., cy - 8., 63., 16.);
        tint(area, rgb);
        let arrow = if m.delta.starts_with('+') {
            "↗ "
        } else if m.delta.starts_with('-') {
            "↘ "
        } else {
            ""
        };
        text(&format!("{arrow}{}", m.delta), area, 9., bold, rgb, true)?;
    }
    let more_rect = rect(418., h - 25., 48., 17.);
    panel(
        more_rect,
        8.5,
        color(sky, if ctx.light { 0.12 } else { 0.14 }),
        color(sky, 0.30),
    );
    text(&drawer.more, more_rect, 9.2, bold, sky, true)?;

    Ok(())
}
fn draw_species_panel(
    ctx: &DrawerPaint<'_>,
    drawer: &crate::Drawer,
    sp: &crate::SpeciesPanel,
) -> Result<()> {
    let DrawerPaint {
        target,
        light,
        pick,
        panel,
        solid,
        text,
        text_right,
        bold,
        medium,
        ink,
        muted,
        sky,
        amber,
        surface,
        border,
        y,
        ..
    } = *ctx;
    let fuchsia = pick(0xc026d3, 0xe879f9);
    let fuchsia_hi = pick(0xe879f9, 0xf5d0fe);
    let fuchsia_ink = pick(0x86198f, 0xf5d0fe);
    let gold_hi = pick(0xfbbf24, 0xfef08a);
    let gold_ink = pick(0xb45309, 0xfde68a);
    let purple = pick(0x9333ea, 0xc084fc);
    let purple_hi = pick(0xc084fc, 0xe9d5ff);
    let purple_ink = pick(0x6b21a8, 0xe9d5ff);

    // Main frosted glass species card with subtle top glass specular edge
    let card_rect = rect(15., y + 190., 454., 202.);
    fill_linear_rect(
        target,
        card_rect,
        13.,
        &[
            (0., color(surface, if light { 0.56 } else { 0.50 })),
            (1., color(surface, if light { 0.40 } else { 0.36 })),
        ],
        true,
    )?;
    panel(card_rect, 13., color(0, 0.), border);
    fill_linear_rect(
        target,
        rect(28., y + 190.8, 428., 1.0),
        0.5,
        &[
            (0., color(0xffffff, 0.)),
            (0.5, color(0xffffff, if light { 0.72 } else { 0.16 })),
            (1., color(0xffffff, 0.)),
        ],
        false,
    )?;

    // Header: title + soft pill badge for "(N 种 · M 条/只)"
    let title_w = (sp
        .title
        .chars()
        .map(|c| if c.is_ascii() { 6. } else { 10.8 })
        .sum::<f32>()
        + 4.)
        .clamp(48., 118.);
    text(
        &sp.title,
        rect(25., y + 196., title_w, 20.),
        10.5,
        bold,
        ink,
        false,
    )?;
    if !sp.meta.is_empty() {
        let meta_w = (sp
            .meta
            .chars()
            .map(|c| if c.is_ascii() { 5.2 } else { 9.2 })
            .sum::<f32>()
            + 12.)
            .clamp(46., (192. - title_w).max(46.));
        let meta_rect = rect(25. + title_w + 3., y + 198., meta_w, 16.);
        panel(
            meta_rect,
            8.,
            color(muted, if light { 0.11 } else { 0.13 }),
            color(muted, 0.18),
        );
        text(&sp.meta, meta_rect, 8.6, medium, muted, true)?;
    }

    // 4 rarity filter pills: 全部 | • 焕彩 N | • 金 N | • 紫 N
    let pill_specs = [
        (224., 44., sky, 0x7dd3fc),
        (271., 62., fuchsia, fuchsia_hi),
        (336., 58., amber, gold_hi),
        (397., 62., purple, purple_hi),
    ];
    for (i, (px, pw, rgb, hi)) in pill_specs.into_iter().enumerate() {
        let active = sp.filter as usize == i;
        let area = rect(px, y + 197., pw, 18.);
        if active {
            fill_linear_rect(
                target,
                area,
                9.,
                &[
                    (0., color(rgb, if light { 0.22 } else { 0.24 })),
                    (1., color(hi, if light { 0.14 } else { 0.12 })),
                ],
                false,
            )?;
            panel(area, 9., color(0, 0.), color(rgb, 0.52));
        } else {
            panel(
                area,
                9.,
                color(muted, if light { 0.08 } else { 0.09 }),
                color(muted, 0.13),
            );
        }
        let label = sp.filters.get(i).map(String::as_str).unwrap_or_default();
        let pill_font = if label.chars().count() > 6 { 7.8 } else { 8.8 };
        if i > 0 {
            let dot_alpha = if active { 1.0 } else { 0.72 };
            panel(
                rect(px + 6., y + 203.75, 4.5, 4.5),
                2.25,
                color(rgb, dot_alpha),
                color(0, 0.),
            );
            text(
                label,
                rect(px + 12., y + 197., pw - 14., 18.),
                pill_font,
                bold,
                if active { rgb } else { muted },
                true,
            )?;
        } else {
            text(
                label,
                area,
                pill_font,
                bold,
                if active { rgb } else { muted },
                true,
            )?;
        }
    }

    // Fluid 4-segment rarity proportion bar (5.5px luminous gradient segments + glass sheen)
    let bar_x = 25.;
    let bar_y = y + 220.;
    let bar_w = 434.;
    let bar_h = 5.5;
    panel(
        rect(bar_x, bar_y, bar_w, bar_h),
        2.75,
        color(muted, 0.14),
        color(muted, 0.10),
    );
    let total_count = sp.total_catches.max(sp.counts.iter().sum());
    if total_count > 0 {
        let seg_grads = [
            (fuchsia, fuchsia_hi),
            (amber, gold_hi),
            (purple, purple_hi),
            (pick(0x64748b, 0x475569), pick(0x94a3b8, 0x94a3b8)),
        ];
        let mut widths = [0.0f32; 4];
        let mut active_indices = Vec::new();
        for (i, &c) in sp.counts.iter().enumerate() {
            if c > 0 {
                let min_w = if i < 3 { 12.0 } else { 6.0 };
                widths[i] = (bar_w * c as f32 / total_count as f32).max(min_w);
                active_indices.push(i);
            }
        }
        let gap = 2.5;
        let avail_w = (bar_w - gap * active_indices.len().saturating_sub(1) as f32).max(4.);
        let sum_w: f32 = widths.iter().sum();
        if sum_w > 0. {
            let scale = avail_w / sum_w;
            for w in &mut widths {
                *w *= scale;
            }
        }
        let mut cursor = bar_x;
        for (pos, &i) in active_indices.iter().enumerate() {
            let mut w = widths[i];
            if pos + 1 == active_indices.len() {
                w = (bar_x + bar_w - cursor).max(2.);
            }
            let alpha = if i == 3 { 0.68 } else { 0.96 };
            let (c0, c1) = seg_grads[i];
            fill_linear_rect(
                target,
                rect(cursor, bar_y, w, bar_h),
                2.75,
                &[(0., color(c0, alpha)), (1., color(c1, alpha))],
                false,
            )?;
            fill_linear_rect(
                target,
                rect(cursor + 1., bar_y + 0.5, (w - 2.).max(1.), 1.1),
                0.55,
                &[(0., color(0xffffff, 0.34)), (1., color(0xffffff, 0.14))],
                false,
            )?;
            cursor += w + gap;
        }
    }

    // Gold / Purple / Radiant drop-rate metrics strip
    draw_species_rarity_rates(
        ctx,
        sp,
        total_count,
        fuchsia,
        fuchsia_ink,
        gold_ink,
        purple,
        purple_ink,
    )?;

    // 2-column structured species cards (5 visible rows × 2 columns = 10 items) with creature icons
    if sp.items.is_empty() {
        let msg = if total_count == 0 {
            &sp.empty
        } else {
            &sp.empty_filter
        };
        text(msg, rect(25., y + 292., 434., 42.), 10.5, medium, muted, true)?;
    } else {
        let col_x = [25., 246.];
        let cell_w = 213.;
        let cell_h = 24.0;
        for (idx, item) in sp.items.iter().take(10).enumerate() {
            let row_idx = idx / 2;
            let col_idx = idx % 2;
            let cx = col_x[col_idx];
            let ry = y + 249. + row_idx as f32 * 26.8;
            let cell = rect(cx, ry, cell_w, cell_h);

            let (accent_bar, dot_rgb, name_rgb, bg_left, bg_right, edge_col, count_bg) =
                if item.radiant {
                    (
                        fuchsia,
                        fuchsia,
                        fuchsia_ink,
                        color(0xd946ef, if light { 0.15 } else { 0.20 }),
                        color(0x38bdf8, if light { 0.08 } else { 0.10 }),
                        color(fuchsia, 0.52),
                        color(fuchsia, if light { 0.14 } else { 0.22 }),
                    )
                } else if item.rarity == "gold" {
                    (
                        amber,
                        amber,
                        gold_ink,
                        color(0xf59e0b, if light { 0.12 } else { 0.14 }),
                        color(0xf59e0b, if light { 0.03 } else { 0.04 }),
                        color(amber, if light { 0.28 } else { 0.26 }),
                        color(amber, if light { 0.12 } else { 0.14 }),
                    )
                } else if item.rarity == "purple" {
                    (
                        purple,
                        purple,
                        purple_ink,
                        color(0xa855f7, if light { 0.11 } else { 0.14 }),
                        color(0xa855f7, if light { 0.03 } else { 0.04 }),
                        color(purple, if light { 0.24 } else { 0.28 }),
                        color(purple, if light { 0.12 } else { 0.14 }),
                    )
                } else {
                    (
                        sky,
                        sky,
                        ink,
                        color(muted, if light { 0.08 } else { 0.10 }),
                        color(muted, if light { 0.03 } else { 0.05 }),
                        color(muted, if light { 0.15 } else { 0.14 }),
                        color(muted, if light { 0.10 } else { 0.14 }),
                    )
                };

            fill_linear_rect(target, cell, 7.5, &[(0., bg_left), (1., bg_right)], false)?;
            if item.radiant {
                draw_linear_border(
                    target,
                    cell,
                    7.5,
                    &[
                        (0., color(0xf0abfc, if light { 0.72 } else { 0.76 })),
                        (0.5, color(0xc084fc, if light { 0.56 } else { 0.62 })),
                        (1., color(0x38bdf8, if light { 0.60 } else { 0.68 })),
                    ],
                    1.15,
                )?;
            } else {
                panel(cell, 7.5, color(0, 0.), edge_col);
            }

            // Left 2.5px vertical rarity accent bar
            fill_linear_rect(
                target,
                rect(cx + 3.2, ry + 4.2, 2.4, cell_h - 8.4),
                1.2,
                &[
                    (0., color(accent_bar, 0.95)),
                    (1., color(if item.radiant { 0x38bdf8 } else { accent_bar }, 0.65)),
                ],
                true,
            )?;

            // Creature icon avatar (19×19 rounded rarity-framed sprite with vector fallback)
            draw_creature_avatar(
                target,
                panel,
                ctx.line,
                solid,
                rect(cx + 8.5, ry + 2.5, 19., 19.),
                item.icon.as_deref(),
                dot_rgb,
                light,
                item.radiant,
                ctx.beach,
            )?;

            let badge_width = |tag: &str, min_w: f32, max_w: f32| {
                (tag.chars()
                    .map(|c| if c.is_ascii() { 5.0 } else { 8.6 })
                    .sum::<f32>()
                    + 7.)
                    .clamp(min_w, max_w)
            };
            let name_left = if item.radiant {
                let tag = if sp.radiant_badge.is_empty() {
                    "焕彩"
                } else {
                    sp.radiant_badge.as_str()
                };
                let badge_w = badge_width(tag, 24., 40.);
                let badge_rect = rect(cx + 30.5, ry + 4.8, badge_w, 14.4);
                fill_linear_rect(
                    target,
                    badge_rect,
                    4.2,
                    &[
                        (0., color(0xd946ef, if light { 0.24 } else { 0.34 })),
                        (1., color(0x8b5cf6, if light { 0.18 } else { 0.26 })),
                    ],
                    false,
                )?;
                panel(badge_rect, 4.2, color(0, 0.), color(fuchsia_hi, 0.55));
                text(tag, badge_rect, 7.4, bold, fuchsia_ink, true)?;
                cx + 33.5 + badge_w
            } else {
                cx + 31.0
            };

            let chip_x = cx + 131.;
            let chip_w = 27.;
            text(
                &item.name,
                rect(name_left, ry, (chip_x - name_left - 3.).max(28.), cell_h),
                9.5,
                bold,
                name_rgb,
                false,
            )?;

            // Subtle structured count chip
            let chip_rect = rect(chip_x, ry + 4.4, chip_w, 15.2);
            panel(chip_rect, 4.8, count_bg, color(0, 0.));
            text(
                &format!("×{}", item.count),
                chip_rect,
                8.6,
                bold,
                if item.radiant { fuchsia_ink } else { ink },
                true,
            )?;

            let priced = item.revenue.starts_with('≈');
            text_right(
                &item.revenue,
                rect(cx + 159., ry, 48., cell_h),
                9.0,
                bold,
                if priced { amber } else { muted },
            )?;
        }
    }

    // Subtle horizontal gradient hairline divider + bottom summary bar
    draw_species_latest_footer(
        ctx,
        drawer,
        sp,
        fuchsia,
        fuchsia_hi,
        fuchsia_ink,
        gold_hi,
        gold_ink,
        purple,
        purple_ink,
    )
}

#[allow(clippy::too_many_arguments)]
fn draw_species_rarity_rates(
    ctx: &DrawerPaint<'_>,
    sp: &crate::SpeciesPanel,
    total_count: u64,
    fuchsia: u32,
    fuchsia_ink: u32,
    gold_ink: u32,
    purple: u32,
    purple_ink: u32,
) -> Result<()> {
    let DrawerPaint {
        light,
        panel,
        solid,
        text,
        text_right,
        bold,
        medium,
        muted,
        amber,
        y,
        ..
    } = *ctx;
    let rate_y = y + 229.;
    let gold_n = if sp.gold_total > 0 {
        sp.gold_total
    } else {
        sp.counts[1]
    };
    let purple_n = if sp.purple_total > 0 {
        sp.purple_total
    } else {
        sp.counts[2]
    };
    let radiant_n = sp.radiant_total.max(sp.counts[0]);
    let pct_str = |n: u64| -> String {
        if total_count > 0 {
            format!("{:.1}%", ((n as f64 / total_count as f64) * 100.).min(100.))
        } else {
            "—".into()
        }
    };
    let mut rx = 25.;
    let rate_chips: Vec<(String, u32, u32, bool)> = vec![
        (format!("出金 {}", pct_str(gold_n)), amber, gold_ink, gold_n > 0),
        (
            format!("出紫 {}", pct_str(purple_n)),
            purple,
            purple_ink,
            purple_n > 0,
        ),
    ];
    for (label, dot_col, ink_col, active_val) in rate_chips {
        let cw = (label
            .chars()
            .map(|c| if c.is_ascii() { 5.2 } else { 9.0 })
            .sum::<f32>()
            + 18.)
            .clamp(66., 112.);
        let cr = rect(rx, rate_y, cw, 15.);
        panel(
            cr,
            7.5,
            color(
                if active_val { dot_col } else { muted },
                if active_val {
                    if light { 0.11 } else { 0.14 }
                } else {
                    0.07
                },
            ),
            color(
                if active_val { dot_col } else { muted },
                if active_val { 0.30 } else { 0.12 },
            ),
        );
        solid(
            rect(rx + 5.5, rate_y + 5.2, 4.6, 4.6),
            2.3,
            if active_val { dot_col } else { muted },
        );
        text(
            &label,
            rect(rx + 12., rate_y, cw - 15., 15.),
            8.4,
            bold,
            if active_val { ink_col } else { muted },
            false,
        )?;
        rx += cw + 6.;
    }
    if radiant_n > 0 {
        let label = format!(
            "{} {}",
            if sp.radiant_badge.is_empty() {
                "焕彩"
            } else {
                sp.radiant_badge.as_str()
            },
            pct_str(radiant_n)
        );
        let cw = (label
            .chars()
            .map(|c| if c.is_ascii() { 5.2 } else { 9.0 })
            .sum::<f32>()
            + 18.)
            .clamp(68., 118.);
        let cr = rect(rx, rate_y, cw, 15.);
        panel(
            cr,
            7.5,
            color(fuchsia, if light { 0.14 } else { 0.18 }),
            color(fuchsia, 0.42),
        );
        solid(rect(rx + 5.5, rate_y + 5.2, 4.6, 4.6), 2.3, fuchsia);
        text(
            &label,
            rect(rx + 12., rate_y, cw - 15., 15.),
            8.4,
            bold,
            fuchsia_ink,
            false,
        )?;
    }
    if total_count > 0 {
        let combined = (gold_n + purple_n).min(total_count);
        text_right(
            &format!("金紫合计 {:.1}%", (combined as f64 / total_count as f64) * 100.),
            rect(340., rate_y, 119., 15.),
            8.4,
            medium,
            muted,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn draw_species_latest_footer(
    ctx: &DrawerPaint<'_>,
    drawer: &crate::Drawer,
    sp: &crate::SpeciesPanel,
    fuchsia: u32,
    fuchsia_hi: u32,
    fuchsia_ink: u32,
    gold_hi: u32,
    gold_ink: u32,
    purple: u32,
    purple_ink: u32,
) -> Result<()> {
    let DrawerPaint {
        target,
        h,
        light,
        panel,
        solid,
        text,
        text_right,
        bold,
        medium,
        ink,
        muted,
        sky,
        amber,
        ..
    } = *ctx;
    let badge_width = |tag: &str, min_w: f32, max_w: f32| {
        (tag.chars()
            .map(|c| if c.is_ascii() { 5.2 } else { 9.5 })
            .sum::<f32>()
            + 8.)
            .clamp(min_w, max_w)
    };
    let fy = h - 29.;
    fill_linear_rect(
        target,
        rect(24., fy - 3.5, 436., 1.0),
        0.5,
        &[
            (0., color(muted, 0.)),
            (0.2, color(muted, if light { 0.20 } else { 0.16 })),
            (0.8, color(muted, if light { 0.20 } else { 0.16 })),
            (1., color(muted, 0.)),
        ],
        false,
    )?;

    // Bottom summary bar: [最新] time [avatar] [焕彩] name   |   catchRate summary   |   [更多]
    if !sp.latest_name.is_empty() {
        let latest_tag = if sp.latest_badge.is_empty() {
            "最新"
        } else {
            sp.latest_badge.as_str()
        };
        let lb_w = badge_width(latest_tag, 28., 48.);
        let badge = rect(18., fy + 3., lb_w, 15.);
        fill_linear_rect(
            target,
            badge,
            4.5,
            &[
                (0., color(amber, if light { 0.20 } else { 0.24 })),
                (1., color(gold_hi, if light { 0.10 } else { 0.12 })),
            ],
            false,
        )?;
        panel(badge, 4.5, color(0, 0.), color(amber, 0.42));
        text(latest_tag, badge, 8.0, bold, amber, true)?;
        let mut nx = 18. + lb_w + 4.;
        if !sp.latest_time.is_empty() {
            text(&sp.latest_time, rect(nx, fy, 33., 21.), 9.0, medium, muted, false)?;
            nx += 35.;
        }
        let latest_accent = if sp.latest_radiant {
            fuchsia
        } else if sp.latest_rarity == "gold" {
            amber
        } else if sp.latest_rarity == "purple" {
            purple
        } else {
            sky
        };
        draw_creature_avatar(
            target,
            panel,
            ctx.line,
            solid,
            rect(nx, fy + 2.5, 16., 16.),
            sp.latest_icon.as_deref(),
            latest_accent,
            light,
            sp.latest_radiant,
            ctx.beach,
        )?;
        nx += 20.;
        if sp.latest_radiant {
            let tag = if sp.radiant_badge.is_empty() {
                "焕彩"
            } else {
                sp.radiant_badge.as_str()
            };
            let rb_w = badge_width(tag, 26., 44.);
            let rb = rect(nx, fy + 3., rb_w, 15.);
            fill_linear_rect(
                target,
                rb,
                4.5,
                &[
                    (0., color(0xd946ef, if light { 0.22 } else { 0.30 })),
                    (1., color(0x8b5cf6, if light { 0.16 } else { 0.22 })),
                ],
                false,
            )?;
            panel(rb, 4.5, color(0, 0.), color(fuchsia_hi, 0.50));
            text(tag, rb, 7.6, bold, fuchsia_ink, true)?;
            nx += rb_w + 4.;
        }
        let latest_rgb = if sp.latest_radiant {
            fuchsia_ink
        } else if sp.latest_rarity == "gold" {
            gold_ink
        } else if sp.latest_rarity == "purple" {
            purple_ink
        } else {
            ink
        };
        text(
            &sp.latest_name,
            rect(nx, fy, (242. - nx).max(40.), 21.),
            9.5,
            bold,
            latest_rgb,
            false,
        )?;
    }
    if !sp.summary.is_empty() {
        text_right(
            &sp.summary,
            rect(244., fy, 168., 21.),
            9.0,
            medium,
            muted,
        )?;
    }
    let more_rect = rect(418., fy + 2., 48., 17.);
    panel(
        more_rect,
        8.5,
        color(sky, if light { 0.12 } else { 0.14 }),
        color(sky, 0.30),
    );
    text(&drawer.more, more_rect, 9.2, bold, sky, true)?;
    Ok(())
}

fn draw_trend_and_rows(ctx: &DrawerPaint<'_>, drawer: &crate::Drawer) -> Result<()> {
    let DrawerPaint {
        target,
        d2d,
        h,
        light,
        panel,
        solid,
        text,
        bold,
        medium,
        ink,
        muted,
        sky,
        green,
        surface,
        border,
        y,
        fish,
        ..
    } = *ctx;
    let card = |a| (ctx.panel)(a, 13., color(ctx.surface, 0.45), ctx.border);
    let trend = fish && drawer.controls[0].1;
    let footer = if fish { h - 29. } else { y + 2. };
    if !(trend && drawer.species.is_some()) {
        text(
            &drawer.more,
            rect(399., footer, 72., 24.),
            11.,
            bold,
            sky,
            true,
        )?;
    }
    if trend {
        let trend_card = rect(15., y + 44., 454., 140.);
        fill_linear_rect(
            target,
            trend_card,
            13.,
            &[
                (0., color(surface, if light { 0.56 } else { 0.50 })),
                (1., color(surface, if light { 0.40 } else { 0.36 })),
            ],
            true,
        )?;
        panel(trend_card, 13., color(0, 0.), border);
        fill_linear_rect(
            target,
            rect(28., y + 44.8, 428., 1.0),
            0.5,
            &[
                (0., color(0xffffff, 0.)),
                (0.5, color(0xffffff, if light { 0.72 } else { 0.16 })),
                (1., color(0xffffff, 0.)),
            ],
            false,
        )?;
        text(
            &drawer.trend_title,
            rect(29., y + 47., 105., 20.),
            11.,
            bold,
            ink,
            false,
        )?;
        let palette = [0x34d399, 0x38bdf8, 0xfbbf24, 0xfb7185];
        for (i, label) in drawer.trend_labels.iter().take(4).enumerate() {
            let x = 134. + 84. * i as f32;
            let active = drawer.hidden & (1 << i) == 0;
            panel(
                rect(x, y + 49., 79., 17.),
                8.5,
                if active {
                    color(palette[i], if light { 0.11 } else { 0.13 })
                } else {
                    color(surface, 0.35)
                },
                if active {
                    color(palette[i], 0.36)
                } else {
                    color(muted, 0.16)
                },
            );
            solid(
                rect(x + 6., y + 54.8, 5.5, 5.5),
                2.75,
                if active { palette[i] } else { muted },
            );
            text(
                label,
                rect(x + 12., y + 48., 66., 18.),
                if label.chars().count() > 10 { 8. } else { 9. },
                medium,
                if active { ink } else { muted },
                true,
            )?;
            if !active {
                panel(
                    rect(x + 21., y + 57.2, 46., 1.0),
                    0.5,
                    color(muted, 0.58),
                    color(0, 0.),
                );
            }
        }
        let pts = &drawer.trend;
        if pts.is_empty() {
            text(
                &drawer.trend_empty,
                rect(24., y + 90., 436., 62.),
                11.,
                medium,
                muted,
                true,
            )?;
        } else {
            let rate =
                (pts.iter().fold(10_f32, |m, p| m.max(p[1]).max(p[2])) * 1.15 / 10.).ceil() * 10.;
            let count =
                (pts.iter().fold(6_f32, |m, p| m.max(p[3]).max(p[4])) * 1.18 / 5.).ceil() * 5.;
            // Dual Y-axis unit micro-labels (matching v0.3.0-beta.2 IslandTrendChart)
            if !drawer.unit.is_empty() {
                text(
                    &drawer.unit,
                    rect(18., y + 66., 40., 12.),
                    7.8,
                    medium,
                    muted,
                    true,
                )?;
            }
            let right_unit = if drawer.count_unit.is_empty() {
                if ctx.beach { "只" } else { "条" }
            } else {
                drawer.count_unit.as_str()
            };
            text(
                right_unit,
                rect(424., y + 66., 38., 12.),
                7.8,
                medium,
                muted,
                true,
            )?;
            let grid_dash = make_dash_style(d2d, &[3.0, 3.0])?;
            for n in 0..=2 {
                let a = n as f32 / 2.;
                let gy = y + 155. - a * 73.;
                if n == 0 {
                    panel(
                        rect(58., gy, 368., 1.),
                        0.,
                        color(muted, 0.24),
                        color(0, 0.),
                    );
                } else {
                    unsafe {
                        let gbrush = target.CreateSolidColorBrush(&color(muted, 0.16), None)?;
                        target.DrawLine(
                            d2d_point!(58., gy),
                            d2d_point!(426., gy),
                            &gbrush,
                            1.0,
                            &grid_dash,
                        );
                    }
                }
                for (x, peak) in [(18., rate), (426., count)] {
                    text(
                        &format!("{:.0}", a * peak),
                        rect(x, gy - 7.5, 38., 15.),
                        8.6,
                        medium,
                        muted,
                        true,
                    )?;
                }
            }
            let px = |i: usize| {
                if pts.len() == 1 {
                    242.
                } else {
                    58. + 368. * i as f32 / (pts.len() - 1) as f32
                }
            };
            for (i, p) in pts.iter().enumerate() {
                let is_hovered = drawer.point == Some(i);
                text(
                    &format!("{:02}:00", p[0] as u32),
                    rect(px(i) - 18., y + 158., 36., 16.),
                    8.6,
                    if is_hovered { bold } else { medium },
                    if is_hovered { ink } else { muted },
                    true,
                )?;
            }
            let series_styles: [(f32, Option<&[f32]>); 4] = [
                (2.0, None),
                (1.6, Some(&[4.0, 3.0])),
                (1.5, None),
                (1.35, Some(&[3.0, 2.5])),
            ];
            for (k, &rgb) in palette.iter().enumerate() {
                if drawer.hidden & (1 << k) != 0 {
                    continue;
                }
                let coords: Vec<(f32, f32)> = pts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let x = px(i);
                        let denom = if k < 2 { rate } else { count };
                        let v = y + 155. - 73. * (p[k + 1] / denom).clamp(0., 1.);
                        (x, v)
                    })
                    .collect();
                if k < 2 && coords.len() >= 2 {
                    fill_smooth_trend_area(
                        target,
                        d2d,
                        &coords,
                        y + 155.,
                        y + 82.,
                        rgb,
                        if k == 0 {
                            if light { 0.22 } else { 0.24 }
                        } else if light {
                            0.09
                        } else {
                            0.10
                        },
                    )?;
                }
                let (stroke_w, dash) = series_styles[k];
                if coords.len() >= 2 {
                    stroke_smooth_trend_line(target, d2d, &coords, rgb, 0.96, stroke_w, dash)?;
                }
                let last_idx = coords.len().saturating_sub(1);
                for (i, &(x, v)) in coords.iter().enumerate() {
                    let emphasized = drawer.point == Some(i) || (drawer.point.is_none() && i == last_idx && k == 0);
                    let halo = if emphasized { 5.4 } else { 3.6 };
                    let dot = if emphasized { 2.7 } else { 2.0 };
                    panel(
                        rect(x - halo, v - halo, halo * 2., halo * 2.),
                        halo,
                        color(rgb, if emphasized { 0.34 } else { 0.20 }),
                        color(0, 0.),
                    );
                    solid(rect(x - dot, v - dot, dot * 2., dot * 2.), dot, rgb);
                    solid(rect(x - 0.85, v - 0.85, 1.7, 1.7), 0.85, 0xffffff);
                }
            }
            if let Some(i) = drawer.point.filter(|i| *i < pts.len()) {
                let p = pts[i];
                let guide_dash = make_dash_style(d2d, &[3.0, 2.5])?;
                unsafe {
                    let gbrush = target.CreateSolidColorBrush(&color(sky, 0.55), None)?;
                    target.DrawLine(
                        d2d_point!(px(i), y + 74.),
                        d2d_point!(px(i), y + 157.),
                        &gbrush,
                        1.1,
                        &guide_dash,
                    );
                }
                let left = if px(i) < 242. { 158. } else { 60. };
                let tip_rect = rect(left, y + 76., 264., 46.);
                panel(
                    tip_rect,
                    9.,
                    color(if light { 0xffffff } else { 0x0c1424 }, 0.96),
                    color(sky, if light { 0.32 } else { 0.42 }),
                );
                panel(
                    rect(left + 6., y + 82., 36., 34.),
                    6.,
                    color(sky, 0.14),
                    color(sky, 0.28),
                );
                text(
                    &format!("{:02}:00", p[0] as u32),
                    rect(left + 6., y + 82., 36., 34.),
                    9.2,
                    bold,
                    sky,
                    true,
                )?;
                for k in 0..4 {
                    let label = drawer.trend_labels.get(k).map_or("", String::as_str);
                    let value = if k < 2 {
                        format!("{:.1}{}", p[k + 1], drawer.unit)
                    } else {
                        format!("{:.0}", p[k + 1])
                    };
                    let kx = left + 47. + (k % 2) as f32 * 106.;
                    let ky = y + 79. + (k / 2) as f32 * 20.;
                    solid(rect(kx, ky + 7., 4.2, 4.2), 2.1, palette[k]);
                    text(
                        label,
                        rect(kx + 7., ky, 44., 18.),
                        8.2,
                        medium,
                        muted,
                        false,
                    )?;
                    text(
                        &value,
                        rect(kx + 50., ky, 54., 18.),
                        8.8,
                        bold,
                        palette[k],
                        false,
                    )?;
                }
            }
        }
        if let Some(sp) = &drawer.species {
            return draw_species_panel(ctx, drawer, sp);
        }
        text(
            drawer.filters.first().map_or("", String::as_str),
            rect(20., y + 190., 430., 22.),
            11.,
            bold,
            ink,
            false,
        )?;
    } else if fish || drawer.debug {
        let w = 454. / drawer.filters.len().max(1) as f32;
        for (i, label) in drawer.filters.iter().enumerate() {
            let a = rect(
                15. + i as f32 * w,
                y + if fish { 42. } else { 34. },
                w - 3.,
                23.,
            );
            panel(a, 10., color(muted, 0.12), border);
            text(label, a, 10., medium, ink, true)?;
        }
    }
    let top = y + if trend {
        215.
    } else if fish || drawer.debug {
        69.
    } else {
        33.
    };
    let show_detail = drawer.debug && drawer.selection.is_some();
    if fish || drawer.debug {
        card(rect(
            15.,
            top - 3.,
            454.,
            h - top - if show_detail { 105. } else { 27. },
        ));
    }
    if let Some((title, detail)) = &drawer.selection {
        card(rect(15., h - 98., 454., 67.));
        text(title, rect(26., h - 92., 432., 24.), 11., bold, ink, false)?;
        text(
            detail,
            rect(26., h - 67., 432., 24.),
            10.,
            medium,
            muted,
            false,
        )?;
    }
    for (i, (label, warn)) in drawer.rows.iter().enumerate() {
        let ry = top + i as f32 * 23.;
        if drawer.selection.as_ref().is_some_and(|s| s.0 == *label) {
            panel(
                rect(18., ry, 448., 22.),
                7.,
                color(green, 0.12),
                color(green, 0.30),
            );
        } else if i % 2 == 1 {
            panel(
                rect(18., ry, 448., 22.),
                6.,
                color(muted, 0.06),
                color(0, 0.),
            );
        }
        text(
            label,
            rect(23., ry, 438., 22.),
            11.,
            medium,
            if *warn { 0xf97373 } else { ink },
            false,
        )?;
    }
    text(
        &drawer.status,
        rect(
            if fish { 152. } else { 16. },
            h - 23.,
            if fish { 110. } else { 452. },
            18.,
        ),
        10.,
        medium,
        muted,
        true,
    )?;

    Ok(())
}

fn draw_drawer(ctx: &DrawerPaint<'_>, drawer: &crate::Drawer, f: &Capsule) -> Result<()> {
    let DrawerPaint {
        y,
        fish,
        panel,
        muted,
        border,
        pick,
        sky,
        line,
        solid,
        text,
        bold,
        ink,
        surface,
        ..
    } = *ctx;
    let width = if fish {
        113.5
    } else {
        306. / drawer.controls.len().max(1) as f32
    };
    if fish {
        panel(
            rect(15., y + 8., 454., 29.),
            12.,
            color(muted, 0.13),
            border,
        );
    }
    for (i, (label, selected)) in drawer.controls.iter().enumerate() {
        let area = rect(
            if fish { 18. } else { 10. } + i as f32 * width,
            y + if fish { 11. } else { 5. },
            width - 6.,
            22.,
        );
        if *selected {
            fill_linear_rect(
                ctx.target,
                area,
                10.,
                &[
                    (0., color(pick(0xffffff, 0x3b4d66), 0.96)),
                    (1., color(pick(0xf1f5f9, 0x283548), 0.96)),
                ],
                true,
            )?;
            panel(area, 10., color(0, 0.), color(sky, if ctx.light { 0.34 } else { 0.32 }));
        }
        let rgb = if *selected { sky } else { muted };
        if fish {
            let x = 45. + i as f32 * width;
            let v = y + 22.;
            match i {
                0 => line(
                    &[
                        (x, v + 3.),
                        (x + 4., v - 1.),
                        (x + 7., v + 1.),
                        (x + 11., v - 4.),
                    ],
                    rgb,
                ),
                1 => {
                    line(
                        &[
                            (x, v - 3.),
                            (x + 4., v - 3.),
                            (x + 4., v + 3.),
                            (x + 10., v + 3.),
                        ],
                        rgb,
                    );
                    for a in [x, x + 10.] {
                        solid(
                            rect(a - 2., v + if a == x { -5. } else { 1. }, 4., 4.),
                            2.,
                            rgb,
                        );
                    }
                }
                2 => {
                    line(
                        &[
                            (x, v - 1.),
                            (x + 5., v - 4.),
                            (x + 10., v - 1.),
                            (x + 5., v + 2.),
                            (x, v - 1.),
                        ],
                        rgb,
                    );
                    line(&[(x, v + 2.), (x + 5., v + 5.), (x + 10., v + 2.)], rgb);
                }
                _ => line(
                    &[
                        (x, v + 3.),
                        (x + 8., v + 3.),
                        (x + 8., v),
                        (x + 2., v),
                        (x + 2., v - 4.),
                        (x + 10., v - 4.),
                    ],
                    rgb,
                ),
            }
            text(
                label,
                rect(x + 14., v - 11., 53., 22.),
                10.,
                bold,
                rgb,
                true,
            )?;
        } else {
            text(label, area, 10., bold, rgb, true)?;
        }
    }
    if let Some(s) = &drawer.strategy {
        draw_strategy(ctx, drawer, s)?;
    } else if let Some(versions) = &drawer.versions {
        draw_versions(ctx, drawer, versions)?;
    } else if let Some(history) = &drawer.history {
        draw_history(ctx, drawer, history)?;
    } else {
        draw_trend_and_rows(ctx, drawer)?;
    }
    if drawer.menu {
        // Sleek floating glass quick-action pill anchored at bottom-right above "更多"
        // so the top 4-tab switcher is never obscured.
        let menu_rect = rect(152., ctx.h - 66., 314., 32.);
        fill_linear_rect(
            ctx.target,
            menu_rect,
            10.,
            &[
                (0., color(surface, if ctx.light { 0.97 } else { 0.96 })),
                (1., color(pick(0xf1f5f9, 0x0f172a), 0.96)),
            ],
            true,
        )?;
        panel(menu_rect, 10., color(0, 0.), color(sky, if ctx.light { 0.34 } else { 0.40 }));
        fill_linear_rect(
            ctx.target,
            rect(164., ctx.h - 65.2, 290., 1.0),
            0.5,
            &[
                (0., color(0xffffff, 0.)),
                (0.5, color(0xffffff, if ctx.light { 0.80 } else { 0.22 })),
                (1., color(0xffffff, 0.)),
            ],
            false,
        )?;
        let labels = if drawer.more.chars().any(|c| ('一'..='鿿').contains(&c)) {
            [
                "返回顶部",
                if f.locked { "解锁" } else { "锁定" },
                "收起",
                "关闭",
            ]
        } else {
            [
                "Top",
                if f.locked { "Unlock" } else { "Lock" },
                "Collapse",
                "Close",
            ]
        };
        let seg_w = 314. / 4.;
        for (i, label) in labels.iter().enumerate() {
            if i > 0 {
                panel(
                    rect(152. + i as f32 * seg_w, ctx.h - 58., 1., 16.),
                    0.5,
                    color(muted, 0.22),
                    color(0, 0.),
                );
            }
            text(
                label,
                rect(152. + i as f32 * seg_w, ctx.h - 66., seg_w, 32.),
                9.8,
                bold,
                if i == 3 { muted } else { ink },
                true,
            )?;
        }
    }
    if let Some(t) = drawer.scrollbar() {
        // Match the transparent track and neutral thumb of the WebView theme.
        // Keep the pointer target wider than the visual mark.
        let (width, alpha) = if drawer.scroll_hover {
            (4., 0.64)
        } else {
            (2., 0.24)
        };
        panel(
            rect(472. - width / 2., t.thumb, width, t.length),
            width / 2.,
            color(muted, alpha),
            color(0, 0.),
        );
    }

    Ok(())
}
