# Ad Copilot — Installation and Running Instructions

EEG Neuromarketing project, BMS College of Engineering (CSE), Group 4.
Equipment: Mitsar EEG amplifier with SmartDRY 19-channel dry-electrode cap (ITIE Knowledge Solutions).

Ad Copilot is a local web app. It runs entirely on one Windows laptop and opens in the browser at
`http://127.0.0.1:8765`. Nothing is hosted online.

---

## 1. What you need

| Item | Needed for | Notes |
|---|---|---|
| Windows 10 or 11, 64-bit | everything | tested on Windows 11 |
| Python **3.11** (64-bit) | everything | installed automatically by `install.bat` (via winget) if missing; or python.org → Python 3.11.x with **"Add python.exe to PATH"** ticked |
| Free disk space | everything | about 500 MB for option 1 (explore), about 3 GB for option 2 (full) |
| Internet connection | installation, AI features | not needed for recording or analysis |
| Mitsar EEG amplifier + SmartDRY 19-ch cap + **EEGStudio Acquisition** | recording new viewers | EEGStudio must have the **LSL Outlet** plug-in turned on (Section 4) |
| OpenAI API key | AI scene labelling and the Ask copilot | optional: without it the app still records, analyses and shows results; Ask falls back to offline answers |

---

## 2. Install (one time)

1. Unzip the project folder anywhere, for example `C:\AdCopilot`.
   Avoid paths with non-English characters.
2. Double-click **`start_app.bat`** (or `install.bat`). The first time, it asks which install you want:
   - **1 = Explore** (press Enter): the app with the study included in this folder: results, scene
     editor, takeaways, copilot. Installs `requirements-viewer.txt`, about 2 minutes.
   - **2 = Full**: also record and analyse new viewers with the EEG cap. Installs the exact tested
     versions from `requirements-tested.txt`, 5–15 minutes.

   It finds Python 3.11 (or installs it with winget), creates a private environment in `.venv`,
   creates the data folders and checks that every package imports. The window ends with
   **"Installation complete"**. To skip the question: `install.bat viewer` or `install.bat full`.
   To switch from option 1 to 2 later, run `install.bat full`.
3. *(Optional, for the AI features)* open **Command Prompt** and run, with your own key:

   ```
   setx OPENAI_API_KEY "sk-..."
   ```

   Close and reopen any terminal afterwards. The key is stored only in your Windows user account,
   never in the project files.

**Manual install** (same result as `install.bat`; use `requirements-viewer.txt` for option 1):

```
cd C:\AdCopilot
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-tested.txt
```

If a pinned version fails to install, use `requirements.txt` instead (same packages, no versions).

---

## 3. Start the app

Double-click **`start_app.bat`**. The browser opens at `http://127.0.0.1:8765`.
Keep the black window open while using the app; close it to stop the app.

Manual start: `.venv\Scripts\python.exe app\server.py`
(add `--no-browser` to not open the browser; set `NM_PORT=8800` to use another port).

---

## 4. EEGStudio setup (only for recording)

1. Connect the Mitsar amplifier, fit the SmartDRY cap, start **EEGStudio Acquisition** and begin
   acquisition.
2. **Settings → Plug-ins → LSL Outlet**: turn it on and set **"Data type to transmit" = "Raw data (in uV)"**.
   The app expects this mode (27 channels at about 252 Hz). "Processed data" has an unstable rate.
3. The LSL stream carries no channel names. Their order is stored in
   `lab_task_psychopy/channel_map.json` and loaded automatically. Only if you change the EEGStudio
   montage or data mode, recalibrate:
   `.venv\Scripts\python.exe lab_task_psychopy\calibrate_channels.py` (see the comments at the top of that file).
4. In the app, the **Record** page shows **"EEGStudio is streaming"** when the stream is found.

Do not run any test stream scripts (`lsl_marker_test.py`, fake EEG streams) while EEGStudio is open —
the recorder could pick the wrong stream.

---

## 5. Using the app

The left sidebar has four pages.

### Ads — add and label the ads
1. **Add a video**: choose an `.mp4` file. It is copied to `data\lab_session\ads\` as `adNN.mp4`.
   (You can also copy videos into that folder directly.)
2. **Analyse with AI**: the labeller listens to the audio, reads the story, finds the camera cuts and
   the exact brand frames (about 2 minutes per ad; needs the OpenAI key). Progress is shown on the card.
3. Open the ad to check its scenes in the scene editor, fix anything wrong, and **approve** it.
   Scenes must exist before a recording of that ad can be analysed.

### Record — record a viewer
1. **Viewer**: a code such as `p07` — never a person's name.
2. **Ads and questions**: pick the ads and the rating questions asked after each ad.
3. **Session**: resting baseline (60 s eyes open + 60 s eyes closed — keep it on), show each ad twice,
   brand recall question.
4. **Before you start**: EEGStudio is streaming, run the **cap contact check** (head map shows each
   electrode as good / weak / bad; reseat the bad ones), brief the viewer.
5. **Start recording**. The task opens full screen on this laptop: fixation cross → ad → grey screen →
   rating questions, for every ad. Press **Esc** to stop early — everything recorded so far is saved.
6. When it finishes, click **Analyse & view results** (about 1–2 minutes per viewer).
   Electrodes without scalp contact are left out automatically; a measure with no usable electrode is
   shown as "not measurable".

### Results — the brain response to an ad
Pick an ad (and one viewer or "All viewers"). The video plays above a chart of the selected measure
(Visual attention, Engagement, Mental effort, Approach) relative to the viewer's rest; ▲/▼ tags mark scenes
that stood out and repeated. The **Takeaways** panel lists what held viewers and ideas to test, and **Ask**
opens the copilot, which answers questions about the data and jumps the video to the moments it cites.
**Export** downloads the scene values as CSV.

### Home
Overview of ads (labelled / reviewed / recorded) and viewers, and the next step.

---

## 6. Where data is stored

Everything stays in the project folder, on this laptop:

| Path | Contents |
|---|---|
| `data\lab_session\ads\` | ad videos |
| `data\lab_session\scenes\` | AI / human scene labels per ad |
| `data\lab_session\<viewer>_raw.fif` | EEG + markers of one session |
| `data\lab_session\<viewer>_ratings.csv`, `_framelog.csv`, `_session.json` | ratings, frame timing, session settings |
| `data\lab_session\neuro.db` | SQLite database with all computed values (rebuilt from the recordings) |

Rebuild the database from all recordings: `.venv\Scripts\python.exe pipeline\scene_values.py`
Analyse one viewer only: `.venv\Scripts\python.exe pipeline\scene_values.py --update p07`

What is sent to OpenAI (only when the AI features are used): ad frames, ad audio for transcription,
and computed numbers. No raw EEG and no names. Requests use `store=False`.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `install.bat`: "Could not install Python automatically" | Install Python 3.11 (64-bit) from python.org with "Add to PATH", reopen, run again |
| Record page: recording or analysis fails right away | You installed option 1 (explore). Run `install.bat full` |
| Browser shows "can't connect" | `start_app.bat` window must stay open. If port 8765 is busy: `set NM_PORT=8800` then start |
| Record page: no EEG stream | EEGStudio acquisition running? LSL Outlet on? Firewall allowing EEGStudio? |
| Contact check: many electrodes bad | Reseat the cap, part the hair under each electrode, check the reference electrode |
| "Analysis failed" | Open **Technical log** on the Record page; the first line shows the error. Usually a missing scene file: label the ad on the Ads page first |
| Ad video stays black at the start | Wait — the first frame can take a few seconds to decode on a slow laptop |
| Ask says "offline answer" | The OpenAI key is missing or has no credit; the answer is built from the Takeaways instead |
| Files "in use" errors | Pause OneDrive sync while recording or rebuilding the database |

---

## 8. Project folders (source code)

| Folder | Contents |
|---|---|
| `app/` | local web app: `server.py` (HTTP server, standard library only), `copilot.py` (AI copilot with fixed database tools), `insights.py` (takeaways), `static/` (pages, styles, bundled fonts) |
| `lab_task_psychopy/` | recording: `ad_viewing_task.py` (PsychoPy task), `lsl_recorder.py`, `contact_check.py`, `session_config.py`, calibration and test tools |
| `pipeline/` | analysis: `preprocess_mne.py` (reference fix, quality check, ICA), `extract_neuromarketing_features.py` (the four measures), `scene_values.py` (scene values → `neuro.db`), `label_scenes.py` + `scene_detector.py` + `ad_audio.py` (AI scene labeller), `build_replay.py` (offline replay page) |
| `pipeline/decode_lda.py`, `decode_eegnet.py`, `download_and_epoch.py` | Review-1 reconstruction of the public OpenNeuro dataset ds002739 (shrinkage-LDA vs EEGNet). Separate from the app; additionally needs PyTorch and the AWS CLI |
| `lab_task/` | first-version pygame tasks with manual markers (superseded, kept for reference) |
