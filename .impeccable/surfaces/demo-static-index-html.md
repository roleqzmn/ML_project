---
version: 1
slug: "demo-static-index-html"
primary_target: "demo/static/index.html"
related_targets: []
---

Scope: the single page of the voice-access demo (`demo/static/index.html`), Operate mode.
Audience and job: the team on a classroom projector, and the team testing the model. Record or upload a voice clip, then read the verdict and its basis.
Constraints: English UI, local FastAPI backend, plain HTML/CSS/JS, no framework.
User choice: the category standard played straight ("Klasyczny, czysty"). Reference products assumed, not named by the user: Apple Voice Memos (recording), Stripe dashboard (numbers and tables).

## Direction contract

THESIS: One task column: input, then verdict, then evidence. The page refuses the ML-demo default of a gradient hero, a stack of cards, a confidence gauge and a chat-like transcript.
OWN-WORLD: White paper ground with a cool grey second layer, near-black ink, one blue accent for actions and focus only, green and red only on the verdict. A system sans, tabular figures for every number, hairline rules instead of cards, 8 px radius.
STORY: The visitor sees two plain ways in (record or upload), speaks or drops a file, and sees a large word: "Wpuszczony" or "Odmowa". Underneath, a scale shows the mean score against the threshold. The team opens the fragment table to play each chunk the model heard and read its score.
FIRST VIEWPORT: The title and the loaded model line at the top. A Nagraj / Wczytaj plik switch, then a large record button with a live waveform of the microphone input and a timer. The primary "Sprawdź" button sits under the input. The verdict appears below and scrolls into view.
FORM: Category standard (canon), chosen by the user over the assigned direction. seed:15f4a05de84ca7e1. Signature move: the live microphone waveform drawn while recording, which becomes the static waveform of the recording, with the detected speech chunks marked on it.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
