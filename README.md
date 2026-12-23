# SignBridge | Real-time ASL alphabet recognition

SignBridge uses a laptop webcam to identify **24 static American Sign Language letters**. The live view overlays hand landmarks on the camera feed and shows the predicted letter, confidence, frame rate and processing time. Practice mode compares your hand shape with a letter you choose.

**Python 3.11 · OpenCV · MediaPipe · NumPy · scikit-learn · Streamlit**

## How it works

1. OpenCV captures a mirrored webcam frame. MediaPipe locates 21 hand landmarks.
2. The app measures each point relative to the wrist and scales the coordinates by hand size.
3. An Extra Trees classifier uses 63 coordinates and 105 joint distances to predict a letter.
4. The interface flags predictions below the confidence threshold. The default is 85%.

The bundled model uses 13,991 training examples before horizontal mirroring. It recognizes individual hand shapes. J and Z require motion and are excluded from the static classifier.

## Evaluation

| Test set | Usable hands | Original Random Forest | Combined Extra Trees |
| --- | ---: | ---: | ---: |
| Starter landmarks | 936 of 936 | 94.98% | 96.90% |
| Held-out ASL Alphabet photos | 466 of 2,160 | 57.30% | 90.34% |
| Supplied ASL Alphabet examples | 14 of 24 | 28.57% | 85.71% |

Accuracy measures the top prediction **only when landmarks were available**. On the held-out photos the combined system identified 421 of 2,160 images correctly, including detection failures in the denominator. Four letters had no usable detections in that block. The datasets lack verified signer separation, so these scores cannot establish accuracy for new webcam users.

## Quick start on Windows

Install 64-bit Python 3.11 and Git, then run the following in PowerShell.

```powershell
git clone https://github.com/Harshmagar99/SignBridge.git
cd SignBridge
& ".\Start SignBridge.bat"
```

You can also double-click **Start SignBridge.bat** inside the project folder. The launcher installs dependencies in a virtual environment and copies the bundled model into the local models directory. Only use Joblib model files from sources you trust.

Open [SignBridge locally](http://127.0.0.1:8501) if the browser does not open automatically. Keep the console running and press Ctrl+C to shut down. Use one browser tab on the computer with the webcam.

## First session

1. Choose **Live recognition** and **Start camera**. If Windows blocks access, enable camera access for desktop apps. If the wrong device opens, stop and change the camera number.
2. Show one well-lit hand, including the wrist. Live recognition displays the current sign and confidence. Guesses below the threshold are marked as low confidence.
3. In Learn, hold the target steady for at least 0.6 seconds and six confident frames. Lower your hand for at least 0.3 seconds to repeat the same sign. Feedback compares a prediction to the target, so a match does not establish signing proficiency.

The classifier vote is a confidence estimate, not a calibrated probability. Unfamiliar shapes may trigger letters even at 85%. Record diverse UNKNOWN examples and increase the threshold if needed.

## Personalize

Use Record signs with a non-identifying participant code. Each static recording saves 30 raw landmark rows to dataset/landmarks.csv with a unique session ID. Change angle, distance, lighting and background between takes. Aim for 300–500 frames per letter and 500–1,000 UNKNOWN frames across several people. Select Retrain static model to include all local rows. Back up the CSV before editing it. Move it out of dataset and rebuild to remove personalization. Only load trusted local models because Joblib can execute code.

Frames are processed locally. Landmark recordings remain on disk until you remove them. Get permission before recording other people. The dark theme is configured in .streamlit/config.toml and can be changed in Streamlit settings.

## Manual setup (PowerShell)

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.setup_model
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

## Tests and retraining

Download the six public starter arrays before running the tests or retraining. The script verifies the files against the original checksums. Live recognition with the bundled model works without downloading any training data.

~~~powershell
.\.venv\Scripts\python.exe -m src.download_starter
.\.venv\Scripts\python.exe -m unittest discover -s tests
~~~

The tests use simulated frames. Run `python webcam_test.py` in the activated environment for a guided physical webcam check. To train only the starter model, run `python -m src.train_model` without the archive caches. This replaces the active model. To restore the shipped model, copy `pretrained/signbridge.pkl` to `models/sign_model.pkl`.

## Local ASL Alphabet training

For the combined model, extract [ASL Alphabet by Akash Nagaraj](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) under `~/Downloads/archive (1)`. The expected subfolders are `asl_alphabet_train/asl_alphabet_train/A` through Y and `asl_alphabet_test/asl_alphabet_test`. The photos and personal recordings are excluded from Git.

The import reads Downloads/archive (1) without changing the photos. Run these commands from the project directory to regenerate missing landmark caches and train the active model.

~~~powershell
.\.venv\Scripts\python.exe -m src.import_asl
.\.venv\Scripts\python.exe -m src.train_model
~~~

The importer uses every fifth numbered photo per static letter (600 of 3,000) plus the supplied test image. J, Z, del, space and nothing are excluded. MediaPipe processes photos independently with its lightweight model and a detection confidence threshold of 0.45. The live camera uses tracking and a 0.65 detection threshold. Photos without usable landmarks are skipped. Each completed letter is cached in dataset/alphabet. Move this cache aside before changing datasets or sampling settings.

When all 24 caches exist, training combines the starter and photo landmarks. Numbered images through 2100 are used for fitting, 2101–2550 for validation and 2551–3000 for testing. The supplied test images are evaluated separately. Two Extra Trees candidates use either normalized coordinates alone or coordinates plus 105 joint distances. Training examples are mirrored horizontally after splitting. Selection averages macro F1 across the two validation sets. The winner is refitted including validation rows, evaluated, then optionally personalized. Reported sample counts exclude mirrored copies.

Model performance compares the combined classifier with models/starter.pkl when available. Accuracy and coverage are conditional on detecting a hand. The gallery contains only one supplied test photo per static letter. Adjacent photos and signer overlap can make even block-based tests optimistic. Use fresh webcam sessions to check real-world performance. To revert, close the app and copy models/starter.pkl over models/sign_model.pkl. Retraining with all caches present will use the combined pipeline again.

## Starter data and evaluation

The six .npy arrays in dataset are from [Siruyy, asl-static-landmarks-v1](https://huggingface.co/datasets/Siruyy/asl-static-landmarks-v1/tree/main) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the creator and link the license when sharing. The arrays are unchanged. Training reverses standardization with the supplied mean and standard deviation, takes the first 63 values as MediaPipe XYZ triplets, subtracts the wrist and divides by the farthest landmark distance.

The downloaded arrays contain IDs 0–25 despite the card describing 24 static letters. The mapping assumes alphabetical order based on fingertip patterns. No label encoder was supplied. IDs 9 and 25 are excluded. Verify on your own signs before relying on it.

The original 80/20 split is preserved. A stratified 18% of the training partition selects between Random Forest and distance-weighted KNN on macro F1. The winner is refitted on the source training set and evaluated on the source test set. The report shows this benchmark even after personalization. The deployed model then includes local data. Signer and session IDs are unavailable for starter data, so adjacent or related frames may inflate scores. For an independent evaluation, keep new test signers out of training. The performance page measures classifier time alone. Live timing includes capture and preview submission but excludes browser rendering.

## Optional motion experiment

Use Record signs → Motion. Collect many independent 30-frame clips per movement from at least three people, using consistent participant codes across labels. Start with J, Z and UNKNOWN. Use verified one-handed signs only. Keep the hand visible during each clip and use similar signing speeds at training and inference. A lost hand resets capture. Each clip goes to dataset/sequences/id_PARTICIPANT/LABEL. The first wrist anchors the sequence, preserving subsequent wrist travel.

~~~powershell
.\.venv\Scripts\python.exe -m pip install tensorflow==2.19.1
.\.venv\Scripts\python.exe -m src.train_lstm
~~~

Reopen Live recognition and select Motion. Present one movement, then remove the hand before the next clip. The LSTM reserves whole participants for validation and testing. Three people permit only one per split. More signers and repeated trials are needed for meaningful evaluation. The project does not include motion recordings or pretrained motion weights. It does not model two hands, face, body position or continuous sign language grammar.
