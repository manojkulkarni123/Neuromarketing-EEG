# Ad Copilot — demo video script (≈ 2 min 55 s)

Read the narration at a normal pace (~140 words per minute). [PHOTO] = insert the device photo in editing.

## Part 1 — Why, what we aim for, how we do it (0:00 – 1:10)

| Time | On screen | Narration |
|---|---|---|
| 0:00 – 0:06 | Title card: **Ad Copilot — Neuromarketing with EEG and AI** · Group 4, BMSCE CSE × ITIE Knowledge Solutions | *(music only)* |
| 0:06 – 0:18 | Text: **Making ads: cheap** → **Running ads: costly** | "Making an ad has never been cheaper — AI can create ten versions in an afternoon. Running one is still costly. So which version deserves the media budget?" |
| 0:18 – 0:31 | Text: **What people say they prefer ≠ what actually holds them** | "Today that call rests on asking people. But what people say they prefer and what actually holds them aren't the same — and a survey gives one number at the end." |
| 0:31 – 0:41 | Text, one line at a time: **Why it works · Why it doesn't · What to change** | "We want to see through that gap: why one ad works, why another doesn't, and what to change before the money is spent." |
| 0:41 – 0:52 | **[PHOTO]** Mitsar amplifier + dry cap on a viewer | "So we built Ad Copilot. A 19-channel EEG cap records the viewer's brain while they watch, synced to every frame of the ad." |
| 0:52 – 1:10 | Four tiles: **Visual attention · Engagement · Mental effort · Approach** (one-line meaning under each) | "We measure four things: visual attention — are their eyes locked on; engagement — how strongly they react; mental effort — how hard they work to follow; and approach — drawn in, or pulling away. AI maps every moment to the ad's scenes and brand shots." |

## Part 2 — Web app walkthrough (1:10 – 2:45)

| Time | On screen (do this) | Narration |
|---|---|---|
| 1:10 – 1:15 | **Home** page | "This is Ad Copilot. Home shows our ads, viewers and the next step." |
| 1:15 – 1:35 | **Ads** → point at an ad card's **Analyse with AI** → open **ad12** in the **scene editor**, press Play for 3 s | "Add any ad, and the AI listens to the audio, follows the story and finds every scene and brand moment. A cut detector fixes the exact frame; a person reviews it here and approves." |
| 1:35 – 1:57 | **Record** → viewer code `p07` → ad cards with question chips → scroll to **Before you start** → **Check cap contact** (head map) | "To record, we enter a code — never a name — pick the ads and questions, and check every electrode's contact. The viewer rests for two minutes, then watches each ad twice, so real responses stand out from noise." |
| 1:57 – 2:22 | **Results** → `ad12` → press Play; switch tabs **Visual attention → Engagement**; hover a ▲ tag; point at **Takeaways** | "Results put the ad and the brain response on one timeline, second by second, against the viewer's own resting level. Solid line, first viewing; dashed, second. Takeaways only appear where both viewings agree." |
| 2:22 – 2:45 | Click **Ask the copilot** → click **"How did this viewer respond to this ad compared with the other ads they watched?"** → click a **▶ 5.7 s** chip | "And anyone can ask questions in plain English. The copilot answers from our data only, checks every number it states, and jumps the video to the moment it's talking about." |

## Part 3 — Close (2:45 – 2:55)

| Time | On screen | Narration |
|---|---|---|
| 2:45 – 2:55 | Closing card: **Ad Copilot** · team names · Guide: Prof. Amit Pradhan · ITIE Knowledge Solutions | "Ad Copilot: test the ad on the brain before you spend on the airtime." |

## Before you record
- App running (`start_app.bat`), browser at 1920×1080, zoom 100 %, light theme, Windows **Do not disturb** on.
- **Ask the copilot question once before recording** so the answer appears instantly on camera (saved answer).
- Open in tabs: `127.0.0.1:8765/home`, `/ads`, `/review?ad=ad12`, `/record`, `/results?ad=ad12&m=alertness`.
- The cap-contact check needs EEGStudio streaming. Without the cap, skip the click and show the checklist only.
- Record with Snipping Tool → Record (or Win + Alt + R), edit in Clipchamp: trim, add the title cards, measure tiles, photo and voice-over, export 1080p.
- Refer to the viewer only as "p06"; don't show the terminal or the API key.
