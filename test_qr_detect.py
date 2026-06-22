"""
Quick QR detection diagnostic — now tests the FIXED code logic.
"""
import sys
import cv2
import numpy as np

def test_qr_fixed(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"ERROR: Cannot read {image_path}")
        return

    print(f"Image loaded: {img.shape}")

    # Preprocess (same as detect_qr_codes)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    gray = cv2.filter2D(gray, -1, kernel)

    found_bboxes = []

    for scale in [1.0, 2.0, 3.0]:
        h_, w_ = gray.shape[:2]
        if scale > 1.0:
            g = cv2.resize(gray, (int(w_*scale), int(h_*scale)), interpolation=cv2.INTER_CUBIC)
        else:
            g = gray.copy()

        det = cv2.QRCodeDetector()

        # Test detectAndDecodeMulti WITH the fix
        try:
            ok, decoded_list, points_list, _ = det.detectAndDecodeMulti(g)
            if ok and points_list is not None and len(points_list) > 0:
                dec_padded = list(decoded_list) if decoded_list else []
                while len(dec_padded) < len(points_list):
                    dec_padded.append('')
                for decoded, pts in zip(dec_padded, points_list):
                    if pts is not None and pts.size >= 8:
                        pts_i = (pts / scale).astype(int)
                        xs, ys = pts_i[:,0], pts_i[:,1]
                        x,y = int(xs.min()), int(ys.min())
                        w,h = int(xs.max()-xs.min()), int(ys.max()-ys.min())
                        if w > 10 and h > 10:
                            print(f"  ✅ detectAndDecodeMulti {scale}x: bbox=({x},{y},{w},{h}) data={repr(decoded)}")
                            found_bboxes.append((x,y,w,h))
        except Exception as e:
            print(f"  multi {scale}x error: {e}")

        # Test detectAndDecode (single)
        try:
            decoded_s, pts_s, _ = det.detectAndDecode(g)
            if pts_s is not None and pts_s.size >= 8:
                pts_i = (pts_s.reshape(-1,2) / scale).astype(int)
                xs, ys = pts_i[:,0], pts_i[:,1]
                x,y = int(xs.min()), int(ys.min())
                w,h = int(xs.max()-xs.min()), int(ys.max()-ys.min())
                if w > 10 and h > 10:
                    print(f"  ✅ detectAndDecode {scale}x: bbox=({x},{y},{w},{h}) data={repr(decoded_s)}")
                    found_bboxes.append((x,y,w,h))
        except Exception as e:
            print(f"  single {scale}x error: {e}")

    if found_bboxes:
        print(f"\n🎯 QR FOUND at: {found_bboxes[0]}")
        # Draw it on the image and save
        x,y,w,h = found_bboxes[0]
        out = img.copy()
        cv2.rectangle(out, (x,y), (x+w,y+h), (0,255,0), 3)
        cv2.imwrite('qr_debug_output.jpg', out)
        print("  Saved qr_debug_output.jpg — green box shows detected QR region")
    else:
        print("\n❌ QR NOT found with fixed code. Will try pyzbar...")
        try:
            from pyzbar import pyzbar
            for scale in [1.0, 2.0, 3.0]:
                h_, w_ = gray.shape[:2]
                if scale > 1.0:
                    g = cv2.resize(gray, (int(w_*scale), int(h_*scale)), interpolation=cv2.INTER_CUBIC)
                else:
                    g = gray.copy()
                codes = pyzbar.decode(g)
                if codes:
                    print(f"  pyzbar {scale}x: FOUND {len(codes)} codes")
                    for c in codes:
                        r = c.rect
                        x,y,w,h = int(r.left/scale),int(r.top/scale),int(r.width/scale),int(r.height/scale)
                        print(f"    bbox=({x},{y},{w},{h}) data={c.data}")
                        found_bboxes.append((x,y,w,h))
        except ImportError:
            print("  pyzbar: DLL missing")

if __name__ == '__main__':
    import glob, os
    if len(sys.argv) >= 2:
        test_qr_fixed(sys.argv[1])
    else:
        uploads = glob.glob('uploads/*')
        if uploads:
            latest = max(uploads, key=os.path.getmtime)
            print(f"Testing on: {latest}\n")
            test_qr_fixed(latest)
        else:
            print("No uploads found. Pass image path as argument.")
