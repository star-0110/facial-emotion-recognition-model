# Harmonization Report

## Haar Face-Box Measurement
- Detector: OpenCV `haarcascade_frontalface_default.xml` (`scaleFactor=1.1, minNeighbors=3`)
- Random seed: `42`
- **100×100 set (300 random non-neutral train images):**
  - Detected: `105 / 300` (`35.0%`)
  - Median `face_width / image_width`: `0.8900`
- **Hi-res `neutral` set (300 random neutral train images):**
  - Detected: `288 / 300` (`96.0%`)
  - Median `face_width / image_width`: `0.6758`
- **Derived center-crop fraction:** `0.6758 / 0.8900 = 0.7593`

## `harmonize(pil_img)` Pipeline
1. If `pil_img.size != (100, 100)`: center-crop to `0.7593` of width and height, then resize to `100×100` using `cv2.INTER_AREA`.
2. Images already `100×100` pass through unchanged.
3. All images then share `Resize(224, BICUBIC) -> ToTensor -> Normalize(mean, std)`.

Visual comparison saved to `outputs/harmonize_grid.png`.
