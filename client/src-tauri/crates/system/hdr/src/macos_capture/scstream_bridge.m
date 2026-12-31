// Persistent ScreenCaptureKit SCStream bridge for low-latency macOS window capture.
// Compiled only on macOS (14.0+) via client/src-tauri/crates/obsyc-core/build.rs.
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

// Opaque handle type exposed to Rust FFI; backed by a CFBridgingRetain'd ObsycSCStreamBox.
typedef struct ObsycSCStream ObsycSCStream;

@class ObsycSCDelegate;

static void compute_capture_size(CGSize frameSize, int32_t targetShortSide, size_t *outW, size_t *outH) {
    double w = frameSize.width;
    double h = frameSize.height;
    if (w <= 0.0 || h <= 0.0) {
        *outW = 1280;
        *outH = 720;
        return;
    }
    if (targetShortSide > 0) {
        double shortSide = (w < h) ? w : h;
        double scale = (double)targetShortSide / shortSide;
        size_t sw = (size_t)llround(w * scale);
        size_t sh = (size_t)llround(h * scale);
        if (sw >= 2 && (sw & 1)) sw += 1;
        if (sh >= 2 && (sh & 1)) sh += 1;
        *outW = sw > 0 ? sw : 1280;
        *outH = sh > 0 ? sh : 720;
    } else {
        size_t sw = (size_t)llround(w);
        size_t sh = (size_t)llround(h);
        if (sw >= 2 && (sw & 1)) sw += 1;
        if (sh >= 2 && (sh & 1)) sh += 1;
        *outW = sw > 0 ? sw : 1280;
        *outH = sh > 0 ? sh : 720;
    }
}

static SCStreamConfiguration *make_stream_config(size_t outW, size_t outH) {
    SCStreamConfiguration *config = [[SCStreamConfiguration alloc] init];
    config.width = outW;
    config.height = outH;
    config.pixelFormat = kCVPixelFormatType_32BGRA;
    config.minimumFrameInterval = CMTimeMake(1, 30);
    config.queueDepth = 2;
    config.showsCursor = NO;
    config.scalesToFit = YES;
    if (@available(macOS 13.0, *)) {
        config.capturesAudio = NO;
    }
    return config;
}

// ARC-managed stream state container.
// Both the opaque Rust handle and ObsycSCDelegate hold strong references to this box
// (via CFBridgingRetain and an atomic strong property), so concurrent ScreenCaptureKit
// callbacks (including `stream:didStopWithError:` on SCKit's internal queue) can never
// race with `pthread_mutex_destroy` or use-after-free when Rust destroys the handle.
@interface ObsycSCStreamBox : NSObject {
@public
    uint32_t _window_id;
    int32_t _target_short_side;
    pthread_mutex_t _lock;
    pthread_cond_t _cond;
    uint8_t *_latest_bgr;
    size_t _latest_cap;
    int32_t _width;
    int32_t _height;
    uint64_t _frame_seq;
    int32_t _stopped;
    // Owned exclusively by the serial capture queue; swapped into _latest_bgr under _lock.
    uint8_t *_staging_bgr;
    size_t _staging_cap;
    size_t _configured_w;
    size_t _configured_h;
    BOOL _reconfiguring;
}
@property(nonatomic, strong) SCStream *stream;
@property(nonatomic, strong) ObsycSCDelegate *delegate;
@property(atomic, strong) dispatch_queue_t queue;
@end

@interface ObsycSCDelegate : NSObject <SCStreamOutput, SCStreamDelegate>
// Atomic strong reference ensures in-flight `didStopWithError:` / `didOutputSampleBuffer:`
// safely retain the box even when `obsyc_scstream_destroy` clears `delegate.box = nil`.
@property(atomic, strong) ObsycSCStreamBox *box;
@end

@implementation ObsycSCStreamBox

- (instancetype)initWithWindowID:(uint32_t)windowID
                 targetShortSide:(int32_t)targetShortSide
                     configuredW:(size_t)configuredW
                     configuredH:(size_t)configuredH {
    self = [super init];
    if (self) {
        _window_id = windowID;
        _target_short_side = targetShortSide;
        _configured_w = configuredW;
        _configured_h = configuredH;
        pthread_mutex_init(&_lock, NULL);
        pthread_cond_init(&_cond, NULL);
    }
    return self;
}

- (void)markStopped {
    pthread_mutex_lock(&_lock);
    _stopped = 1;
    pthread_cond_broadcast(&_cond);
    pthread_mutex_unlock(&_lock);
}

- (void)dealloc {
    free(_latest_bgr);
    _latest_bgr = NULL;
    free(_staging_bgr);
    _staging_bgr = NULL;
    pthread_cond_destroy(&_cond);
    pthread_mutex_destroy(&_lock);
}

@end

static int extract_frame_info(CMSampleBufferRef sampleBuffer, CGRect *outContentRect, BOOL *hasContentRect) {
    if (hasContentRect) {
        *hasContentRect = NO;
    }
    CFArrayRef attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, false);
    if (!attachments || CFArrayGetCount(attachments) == 0) {
        return 1;
    }
    CFDictionaryRef dict = (CFDictionaryRef)CFArrayGetValueAtIndex(attachments, 0);
    if (!dict) {
        return 1;
    }
    CFNumberRef statusRef = (CFNumberRef)CFDictionaryGetValue(dict, (__bridge const void *)SCStreamFrameInfoStatus);
    if (statusRef) {
        NSInteger status = [(__bridge NSNumber *)statusRef integerValue];
        if (status != SCFrameStatusComplete) {
            return 0;
        }
    }
    if (outContentRect && hasContentRect) {
        CFDictionaryRef rectDict =
            (CFDictionaryRef)CFDictionaryGetValue(dict, (__bridge const void *)SCStreamFrameInfoContentRect);
        if (rectDict) {
            CGRect parsed = CGRectZero;
            if (CGRectMakeWithDictionaryRepresentation(rectDict, &parsed)
                && parsed.size.width > 0.0
                && parsed.size.height > 0.0) {
                *outContentRect = parsed;
                *hasContentRect = YES;
            }
        }
    }
    return 1;
}

@implementation ObsycSCDelegate

- (void)stream:(SCStream *)stream
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
                   ofType:(SCStreamOutputType)type {
    ObsycSCStreamBox *box = self.box;
    if (!box || type != SCStreamOutputTypeScreen) {
        return;
    }
    CGRect contentRect = CGRectZero;
    BOOL hasContentRect = NO;
    if (!CMSampleBufferIsValid(sampleBuffer) || !extract_frame_info(sampleBuffer, &contentRect, &hasContentRect)) {
        return;
    }

    // Dynamically update stream capture dimensions if the window was resized or toggled
    // between windowed and fullscreen modes while the persistent stream is active.
    if (hasContentRect && !box->_reconfiguring) {
        size_t desiredW = 0, desiredH = 0;
        compute_capture_size(contentRect.size, box->_target_short_side, &desiredW, &desiredH);
        dispatch_queue_t q = box.queue;
        if (q && (desiredW != box->_configured_w || desiredH != box->_configured_h)) {
            box->_reconfiguring = YES;
            SCStreamConfiguration *newConfig = make_stream_config(desiredW, desiredH);
            [stream updateConfiguration:newConfig completionHandler:^(NSError *error) {
                dispatch_async(q, ^{
                    if (!error) {
                        box->_configured_w = desiredW;
                        box->_configured_h = desiredH;
                    }
                    box->_reconfiguring = NO;
                });
            }];
        }
    }

    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) {
        return;
    }

    if (CVPixelBufferLockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return;
    }

    int32_t w = (int32_t)CVPixelBufferGetWidth(imageBuffer);
    int32_t h = (int32_t)CVPixelBufferGetHeight(imageBuffer);
    size_t src_stride = CVPixelBufferGetBytesPerRow(imageBuffer);
    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(imageBuffer);

    if (w <= 0 || h <= 0 || !base || src_stride < (size_t)w * 4) {
        CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
        return;
    }

    size_t dst_stride = (size_t)w * 3;
    size_t needed = dst_stride * (size_t)h;
    if (box->_staging_cap < needed) {
        uint8_t *grown = (uint8_t *)realloc(box->_staging_bgr, needed);
        if (!grown) {
            CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
            return;
        }
        box->_staging_bgr = grown;
        box->_staging_cap = needed;
    }

    uint8_t *dst = box->_staging_bgr;
    for (int32_t y = 0; y < h; y++) {
        const uint8_t *src_row = base + (size_t)y * src_stride;
        uint8_t *dst_row = dst + (size_t)y * dst_stride;
        for (int32_t x = 0; x < w; x++) {
            dst_row[0] = src_row[0];
            dst_row[1] = src_row[1];
            dst_row[2] = src_row[2];
            src_row += 4;
            dst_row += 3;
        }
    }

    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);

    pthread_mutex_lock(&box->_lock);
    if (!box->_stopped) {
        uint8_t *old_latest = box->_latest_bgr;
        size_t old_cap = box->_latest_cap;
        box->_latest_bgr = box->_staging_bgr;
        box->_latest_cap = box->_staging_cap;
        box->_staging_bgr = old_latest;
        box->_staging_cap = old_cap;
        box->_width = w;
        box->_height = h;
        box->_frame_seq += 1;
        pthread_cond_broadcast(&box->_cond);
    }
    pthread_mutex_unlock(&box->_lock);
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    (void)stream;
    (void)error;
    // Retain a strong local reference via atomic property so `box` stays alive
    // for the entire duration of `markStopped`, even during concurrent destroy.
    ObsycSCStreamBox *box = self.box;
    if (!box) {
        return;
    }
    [box markStopped];
}

@end

static void shutdown_stream_box(ObsycSCStreamBox *box, BOOL stopCapture) {
    if (!box) {
        return;
    }
    [box markStopped];

    SCStream *stream = box.stream;
    ObsycSCDelegate *delegate = box.delegate;
    dispatch_queue_t queue = box.queue;
    if (delegate) {
        // Break retain cycle (box <-> delegate) atomically before clearing queue/stream;
        // any callback already running holds its own local strong reference to `box`.
        delegate.box = nil;
    }
    box.stream = nil;
    box.delegate = nil;
    box.queue = nil;
    if (stream && delegate) {
        [stream removeStreamOutput:delegate type:SCStreamOutputTypeScreen error:nil];
    }
    if (stream && stopCapture) {
        dispatch_semaphore_t stopSem = dispatch_semaphore_create(0);
        [stream stopCaptureWithCompletionHandler:^(NSError *error) {
            (void)error;
            dispatch_semaphore_signal(stopSem);
        }];
        dispatch_time_t stopTimeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2 * NSEC_PER_SEC));
        dispatch_semaphore_wait(stopSem, stopTimeout);
    }
    if (queue) {
        // Drain any in-flight sample handler on the serial capture queue.
        dispatch_sync(queue, ^{});
    }
}

ObsycSCStream *obsyc_scstream_create(uint32_t window_id, int32_t target_short_side) {
    @autoreleasepool {
        __block SCWindow *targetWindow = nil;
        dispatch_semaphore_t contentSem = dispatch_semaphore_create(0);
        [SCShareableContent getShareableContentExcludingDesktopWindows:YES
                                                   onScreenWindowsOnly:NO
                                                     completionHandler:^(SCShareableContent *content, NSError *error) {
            if (!error && content) {
                for (SCWindow *win in content.windows) {
                    if (win.windowID == window_id) {
                        targetWindow = win;
                        break;
                    }
                }
            }
            dispatch_semaphore_signal(contentSem);
        }];

        dispatch_time_t contentTimeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3 * NSEC_PER_SEC));
        if (dispatch_semaphore_wait(contentSem, contentTimeout) != 0 || !targetWindow) {
            return NULL;
        }

        SCContentFilter *filter = [[SCContentFilter alloc] initWithDesktopIndependentWindow:targetWindow];
        size_t outW = 0, outH = 0;
        compute_capture_size(targetWindow.frame.size, target_short_side, &outW, &outH);
        SCStreamConfiguration *config = make_stream_config(outW, outH);

        ObsycSCStreamBox *box = [[ObsycSCStreamBox alloc] initWithWindowID:window_id
                                                                 targetShortSide:target_short_side
                                                                     configuredW:outW
                                                                     configuredH:outH];
        if (!box) {
            return NULL;
        }

        ObsycSCDelegate *delegate = [[ObsycSCDelegate alloc] init];
        delegate.box = box;

        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0
        );
        dispatch_queue_t queue = dispatch_queue_create("org.obsyc.scstream", attr);

        SCStream *stream = [[SCStream alloc] initWithFilter:filter configuration:config delegate:delegate];
        box.stream = stream;
        box.delegate = delegate;
        box.queue = queue;

        NSError *addErr = nil;
        if (![stream addStreamOutput:delegate type:SCStreamOutputTypeScreen sampleHandlerQueue:queue error:&addErr]) {
            shutdown_stream_box(box, NO);
            return NULL;
        }

        __block BOOL started = NO;
        dispatch_semaphore_t startSem = dispatch_semaphore_create(0);
        [stream startCaptureWithCompletionHandler:^(NSError *error) {
            started = (error == nil);
            dispatch_semaphore_signal(startSem);
        }];
        dispatch_time_t startTimeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3 * NSEC_PER_SEC));
        if (dispatch_semaphore_wait(startSem, startTimeout) != 0 || !started) {
            // Even if startCapture timed out and fires `didStopWithError:` later, ARC keeps
            // `box` alive until SCKit releases `delegate` and all callbacks complete.
            shutdown_stream_box(box, YES);
            return NULL;
        }

        return (ObsycSCStream *)CFBridgingRetain(box);
    }
}

int32_t obsyc_scstream_copy_latest(
    ObsycSCStream *state,
    uint8_t *dst,
    size_t dst_cap,
    int32_t *out_w,
    int32_t *out_h,
    size_t *out_needed,
    int32_t timeout_ms
) {
    if (!state) {
        return -1;
    }
    ObsycSCStreamBox *box = (__bridge ObsycSCStreamBox *)state;
    pthread_mutex_lock(&box->_lock);
    if (box->_frame_seq == 0 && !box->_stopped && timeout_ms > 0) {
        struct timeval tv;
        gettimeofday(&tv, NULL);
        struct timespec ts;
        int64_t nsec = (int64_t)tv.tv_usec * 1000LL + (int64_t)timeout_ms * 1000000LL;
        ts.tv_sec = tv.tv_sec + (time_t)(nsec / 1000000000LL);
        ts.tv_nsec = (long)(nsec % 1000000000LL);
        while (box->_frame_seq == 0 && !box->_stopped) {
            int rc = pthread_cond_timedwait(&box->_cond, &box->_lock, &ts);
            if (rc == ETIMEDOUT) {
                break;
            }
        }
    }

    if (box->_stopped) {
        pthread_mutex_unlock(&box->_lock);
        return -1;
    }
    if (box->_frame_seq == 0 || !box->_latest_bgr || box->_width <= 0 || box->_height <= 0) {
        pthread_mutex_unlock(&box->_lock);
        return 0;
    }

    size_t needed = (size_t)box->_width * (size_t)box->_height * 3;
    if (out_w) *out_w = box->_width;
    if (out_h) *out_h = box->_height;
    if (out_needed) *out_needed = needed;

    int32_t result = 2;
    if (dst && dst_cap >= needed) {
        memcpy(dst, box->_latest_bgr, needed);
        result = 1;
    }
    pthread_mutex_unlock(&box->_lock);
    return result;
}

void obsyc_scstream_destroy(ObsycSCStream *state) {
    if (!state) {
        return;
    }
    @autoreleasepool {
        ObsycSCStreamBox *box = (ObsycSCStreamBox *)CFBridgingRelease(state);
        shutdown_stream_box(box, YES);
    }
}
