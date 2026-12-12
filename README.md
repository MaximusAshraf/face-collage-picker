# Collage Picker

A static website (HTML + JS) that runs on GitHub Pages. Pick a folder of photos and it selects the best portraits and small groups, crops each photo to a square (the whole photo, never cutting faces), and builds one collage with the number of photos you ask for (default 350).

**Photos are never uploaded to any server.** All processing happens in your browser.

Live: https://maximusashraf.github.io/face-collage-picker/

## How it works
1. Detects faces in every photo (face-api SSD) and measures: number of people, face size, sharpness.
2. Ranks photos by quality and keeps a photo only if it contains a **new person** (an ArcFace fingerprint per face). The best photo of each person wins.
3. Skips near-duplicate shots of the same scene (a small colour-thumbnail comparison). Look-alikes are only used at the very end, if the target still isn't reached.
4. If the requested number is higher than the number of excellent photos, it fills up with the next levels until the target is reached:
   excellent + new person → excellent but people already seen → good (larger group / less sharp) → has a face but not ideal → no face → look-alike of another photo.
5. Each photo is cropped to a square that keeps all the people inside. The collage downloads as a JPG (plus a ZIP of the squares and a CSV report).

## Options (Advanced settings)
| Option | Default | Meaning |
|---|---|---|
| Photos in collage | 350 | Target number of photos |
| Max people per photo | 4 | More than this is treated as a crowd photo |
| Min face size | 15% | Face height as a percentage of the photo's short side |
| Min sharpness | 120 | Laplacian variance of the face |
| Min photo size | 400 px | Short side of the original photo |
| Same-person sensitivity | 45% | Raise it if different people are merged; lower it if one person counts as new |
| Duplicate-shot sensitivity | 70% | Lower it to treat more photos as "the same shot" |
| Tile size | 256 px | Size of each square in the collage |

## Run locally
```bash
python3 -m http.server 8000
# open http://localhost:8000
```

## Deploy to GitHub Pages
```bash
gh repo create <user>/face-collage-picker --public --source . --push
gh api -X POST repos/<user>/face-collage-picker/pages -f "source[branch]=main" -f "source[path]=/"
# site: https://<user>.github.io/face-collage-picker/
```

## Notes
- The first run downloads the face models (~30 MB) from jsDelivr and Hugging Face; they are then cached in the browser.
- The engine (`faces.js` + `hframe.html`) is the same one used in the Together 11 photo wall and the photo booth.
- Licenses: face-api and Human are MIT. The ArcFace model (InsightFace buffalo_s) is for non-commercial research use only.
- Browser limit: the collage tile size is reduced automatically if the final image would be too large (over 150 megapixels).
