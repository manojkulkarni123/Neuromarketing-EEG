# Ad Copilot: EEG Neuromarketing with AI

Ad Copilot shows, second by second, how a viewer's brain responds to a video ad.
It records EEG with a low-cost 19-channel dry cap while someone watches ads, links
every moment of the signal to the scene on screen, and shows the result in a local
web app with an AI copilot that answers questions about the data.

BMS College of Engineering, CSE major project (Group 4), 2026–27.
Team: Siddhant Sawhney, Manoj Kulkarni, Pranav Easwar, Padma Deepak.
Guide: Prof. Amith Pradhaan.
The Mitsar EEG amplifier, SmartDRY cap and EEGStudio software were provided by
**ITIE Knowledge Solutions** as an industry collaboration.

---

## Run it on your computer (Windows, about 2 minutes)

No EEG equipment is needed to explore the study that comes with this repository.

1. **Get the code.** On GitHub click **Code → Download ZIP** and unzip it anywhere,
   or run `git clone https://github.com/manojkulkarni123/Neuromarketing-EEG.git`.
2. **Double-click `start_app.bat`.** The first time, it asks one question:
   press **Enter** (option 1, "explore the study"). It installs Python 3.11 if you
   don't have it, then the few packages the app needs.
3. **Your browser opens** at `http://127.0.0.1:8765`. Click **Results**, pick an ad
   and press play.

Keep the black window open while you use the app; close it to stop the app.
Next time, `start_app.bat` opens the app straight away.

**Optional: the AI features.** The **Ask** copilot and AI labelling of new ads use
the OpenAI API. To turn them on, run this once in Command Prompt with your own key,
then restart the app:

```
setx OPENAI_API_KEY "sk-..."
```

Without a key everything else works, and **Ask** gives offline answers built from
the takeaways. The key is stored in your Windows account, never in the project files.

### Mac or Linux (explore only, not tested)

```
python3 -m venv .venv
.venv/bin/pip install -r requirements-viewer.txt
.venv/bin/python app/server.py
```

Recording new viewers works only on Windows, because EEGStudio is Windows software.

---

## What to look at first

| Page | What you see |
|---|---|
| **Results** | The ad video above a chart of the brain response, with one playhead. Tabs switch between the four measures. ▲/▼ mark scenes that stood out and repeated on the second viewing. **Takeaways** lists what held viewers and ideas to test. **Ask** opens the copilot; time stamps in its answers jump the video. |
| **Ads** | The 13 ads, their AI scene labels and review status. **Edit scenes** opens the scene editor (film strip, scene and brand lanes). |
| **Record** | Session setup, cap-contact check and the list of recorded viewers (needs the hardware to record). |
| **Home** | Overview and the next step. |

Good examples: **ad07** (Bosch, two viewers, each watched twice), **ad06** (SAP),
and **ad12 / ad13**, two versions of one Kit Kat ad that we made with AI and tested
on the same viewer.

---

## Recording new viewers (needs the EEG hardware)

1. Install the full version: run `install.bat full` (about 15 minutes; it adds
   PsychoPy, MNE and Lab Streaming Layer).
2. Connect the Mitsar amplifier and SmartDRY 19-channel cap, start **EEGStudio
   Acquisition**, and turn on **Settings → Plug-ins → LSL Outlet** with
   **"Data type to transmit" = "Raw data (in uV)"**.
3. In the app, open **Record**: enter a viewer code (never a name), pick the ads and
   questions, run the cap-contact check, and press **Start recording**.
4. When the session ends, click **Analyse & view results**.

Step-by-step details and troubleshooting: [INSTALL.md](INSTALL.md).

---

## How it works

1. **Record.** EEGStudio streams the EEG over Lab Streaming Layer. Our PsychoPy task
   shows a 60 s eyes-open and 60 s eyes-closed rest, then each ad twice (fixation
   cross → ad → grey screen → rating questions). Every video frame shown is logged on
   the same clock as the EEG, so each scene maps to its exact EEG samples.
2. **Clean.** The pipeline repairs a noisy shared reference, drops electrodes with no
   scalp contact, checks the attention electrodes with the eyes-closed alpha rise,
   filters 1–40 Hz and removes eye blinks with ICA.
3. **Measure.** Four established EEG measures are computed for every scene, every ad
   and as a timeline, each relative to the viewer's own rest:

   | Measure | Electrodes | Higher means |
   |---|---|---|
   | Visual attention | back of the head (O1, O2, Pz; else P3, P4) | alpha dropped: eyes and brain on the screen |
   | Engagement | top centre (Cz, Fz) | beta/alpha rose: more alert, emotional intensity |
   | Mental effort | front centre (Fz) | theta rose: working harder to follow |
   | Approach | left vs right front (F3/F4, else F7/F8 or Fp1/Fp2) | more left-frontal activity: drawn in |

4. **Label the ad with AI.** A cut detector finds every camera cut to the exact frame,
   Whisper transcribes the audio, and a vision-language model splits the ad into story
   scenes and finds the brand moments. *The model decides what a scene means; the
   detector decides when it starts.* A person reviews and approves the labels.
5. **Explain.** The app reports a scene as a finding only when every clean viewing
   agrees. The copilot reads the data only through 14 fixed database tools, and a
   checker flags any number in its answer that is not in the data.

The full method, equations and results are in
[Neuromarketing_EEG_Project_Report.pdf](Neuromarketing_EEG_Project_Report.pdf).

### What we found

- Whole-ad levels were stable between a viewer's two viewings (r = 0.62–0.89), and
  mental effort was below rest for every clean ad.
- Scene-by-scene changes of a single viewer repeated no more often than chance
  (21.8 % against 27.0 %). Saying *which moment* of an ad worked needs a group of
  viewers; that group study is the next step.
- **Kit Kat A/B case:** the viewer rated version A 9/9 and version B 1/9 for liking,
  yet watched B at least as closely. What differed was the ad itself: the brand
  appeared earlier and stayed on screen longer in A.
- **Phase one** (reanalysis of the public OpenNeuro dataset ds002739): pre-response
  EEG predicted the upcoming choice, and a simple shrinkage-LDA decoder beat the EEGNet
  deep network on this small dataset. This work is under review as a journal paper
  at IJIES.

---

## Repository map

| Path | Contents |
|---|---|
| `start_app.bat`, `install.bat` | One-click start and install (Windows) |
| `app/` | Local web app: `server.py`, `copilot.py` (AI copilot), `insights.py` (takeaways), `static/` (pages) |
| `lab_task_psychopy/` | Recording: `ad_viewing_task.py` (PsychoPy task), `lsl_recorder.py`, `contact_check.py`, `channel_map.json` |
| `pipeline/` | Analysis: `preprocess_mne.py` (cleaning), `scene_values.py` (measures and database), `label_scenes.py` + `scene_detector.py` + `ad_audio.py` (AI labeller) |
| `pipeline/download_and_epoch.py`, `decode_lda.py`, `decode_eegnet.py` | Phase one: decoding on OpenNeuro ds002739 (needs PyTorch and the AWS CLI) |
| `data/lab_session/` | The study: ad videos, recordings, scene labels, `neuro.db` |
| `poster/`, `submission/` | Final poster, report, presentation and the submission set |
| `requirements-viewer.txt` | Packages for exploring the study (option 1) |
| `requirements-tested.txt`, `requirements.txt` | Full install with tested versions, or unpinned |

---

## Data in this repo

- `data/lab_session/ads/`: the 13 ad videos used as stimuli. ad01–ad11 are existing
  commercials, included for research reproducibility only; all rights belong to their
  owners. **ad12 and ad13 are two Kit Kat versions generated by our team with AI and
  edited by hand. They are student-made test ads, not Nestlé advertising.**
- `data/lab_session/`: EEG recordings (`*_raw.fif`), frame logs, ratings, scene labels
  and the study database `neuro.db`. Viewers appear only as codes (p01–p07; p03 is
  excluded because every electrode lost contact).
- `data/processed/`: phase-one decoding results. The epochs file
  (`eeg_epochs_compact.npz`, 113 MB) is too large for GitHub; rebuild it from the
  public dataset with `pipeline/download_and_epoch.py`.

To rebuild the database from the recordings (full install):
`.venv\Scripts\python.exe pipeline\scene_values.py`

---

## Limitations

- Pilot data: each viewer is reported on their own; results are not population estimates.
- The dry cap kept 10–14 of 19 electrodes per session; measures fall back to other
  electrodes or are marked "not measurable".
- The rest baseline is a still fixation cross, so visual attention for any video sits
  above rest. Compare scenes within an ad instead.
- Frontal asymmetry (Approach) for one person and one ad is close to its noise floor.
