<p align="center">
  <img src="https://raw.githubusercontent.com/bigbabol1/AI-plugin/main/custom_components/ai_plugin/brand/icon@2x.png" alt="AI Plugin" width="128" height="128">
</p>

<h1 align="center">AI Plugin for Home Assistant</h1>

<p align="center">
  <b>A voice-first conversation agent for Home Assistant, built to run well on local LLMs and modest hardware.</b>
</p>

<p align="center">
  <a href="https://github.com/bigbabol1/AI-plugin/releases/latest"><img src="https://img.shields.io/github/v/release/bigbabol1/AI-plugin?style=flat-square&label=release" alt="Latest release"></a>
  <a href="https://hacs.xyz"><img src="https://img.shields.io/badge/HACS-custom-41BDF5?style=flat-square" alt="HACS custom repository"></a>
  <img src="https://img.shields.io/badge/Home%20Assistant-2025.7%2B-18BCF2?style=flat-square&logo=home-assistant&logoColor=white" alt="Home Assistant 2025.7 or newer">
  <a href="https://github.com/bigbabol1/AI-plugin/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/bigbabol1/AI-plugin/test.yml?branch=main&style=flat-square&label=tests" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial-blue?style=flat-square" alt="License: PolyForm Noncommercial 1.0.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#choosing-a-model">Choosing a model</a> ·
  <a href="#features-in-depth">Features</a> ·
  <a href="#configuration-reference">Configuration</a> ·
  <a href="#troubleshooting">Troubleshooting</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

AI Plugin makes any OpenAI-compatible model the **Assist conversation agent** for your home. That includes Ollama, llama.cpp, LM Studio, OpenAI and xAI. It handles device control, sensor questions, timers, web search and memory, by voice or in text.

It is designed around a constraint most agents ignore: **a 7–12B model on an 8 GB GPU**. Common commands skip the LLM entirely. The prompt is kept stable so Ollama can reuse its cache. Replies start speaking after the first sentence. When a model claims it did something it never did, the plugin catches it.

## Highlights

**🎛️ Control center**
- **The AI Plugin page in the sidebar** shows whether the model server answers and how fast, the last 50 turns with the tools and safeguards each one used, and every setting on tabs. Saved facts, diary notes and scheduled items can be edited there. See [Control center](#control-center).
- Diagnostic entities for dashboards: last reply time, turns, safeguard triggers, next alarm, model server and model loaded.

**🎙️ Built for voice**
- Streaming replies: voice pipelines with streaming TTS start talking after the first sentence.
- Follow-up listening: always, never, or **let the model decide** by asking a question.
- Self-echo filtering for satellites whose replies play on a separate speaker.
- First-class voice timers, with an optional announce mode for any speaker.
- **Alarms, reminders and things to do later**: "Wake me up at 7", "Remind me to take out the trash tomorrow at 6", "Turn off the lights in 30 minutes", "Tell me when the printer is done". They survive a restart.
- **A conversation lasts 15 minutes** on a satellite (adjustable under Memory), so "and the bedroom?" still knows what it follows.
- **Calendar by voice**: "What's on tomorrow?", "Put the dentist on my calendar for Friday at 10", and "Delete the dentist on Friday". It asks before removing anything you didn't name.
- **Doors, windows and blinds**: "Are all windows closed?" reads the sensors, "Close all blinds except the bedroom" leaves the bedroom and the awning alone.
- **Messages and moving music**: "Tell Anna dinner is ready", "Tell the kitchen…", "Move the music to the bedroom".
- **Radio and speaker groups**: "Play Radio Eins", "Play jazz on all speakers".
- **Still works when the model is down**: commands go to Home Assistant's own Assist until the model server is back.
- **Voice recognition** *(optional)*: knows who is speaking, so each person gets their own memory. It runs inside Home Assistant, with no add-on and no cloud.
- **Find my phone**: "Where is my phone?" rings it loudly, even on silent.
- **Where people are**: "Where's my wife?", "Is Anna home?", "Who is home?" are answered from Home Assistant's people.
- **Light colours**: "Make the light warm white" or "turn the lights blue" changes the lights in the room you are in. White shades become a colour temperature.
- A short "One second." while a slow web look-up runs, so silence never means the question got lost.

**⚡ Fast on local hardware**
- A deterministic shortcut layer answers common commands in **~0.01–0.05 s** without calling the LLM.
- A cache-stable prompt layout reuses Ollama's prefix cache on every turn.
- On-demand entity discovery tools instead of a YAML entity dump in the prompt.
- Summarization runs in the background, never on the turn that hits the limit.

**🛡️ Grounded, not imagined**
- State questions, actions and time-sensitive questions are checked against the tools the model actually called. A reply made up from nothing gets one corrective re-run.
- Promised actions without a tool call are replaced with an honest failure notice.
- The config flow rejects models that cannot call tools, and warns when the context window is larger than the model supports.

**🧩 Extensible**
- Web search via DuckDuckGo (zero config), Brave, Tavily or SearXNG, plus `browse_url` for reading one page.
- Home Assistant's own Assist tools built in: devices, sensors, exposed scripts, to-do lists and calendars work right after setup, with no MCP server or token to set up.
- More tools from MCP servers over HTTP and stdio.
- An `ai_task` entity so automations can use the same model.
- Per-user long-term memory (`remember` / `recall` / `forget`).
- A diary of earlier conversations, recalled on any device days later; per person, private by default.
- **7 languages**: English, German, French, Spanish, Portuguese, Polish and Dutch. A new language is a single YAML file.

> [!NOTE]
> **Tested end-to-end with Ollama.** The OpenAI-compatible endpoint should work with the other backends, but only Ollama has been run against the prompt suites below. Reports from OpenAI, xAI, LM Studio or llama.cpp setups are welcome.

## Quick start

### Requirements

- Home Assistant **2025.7.0** or newer
- [HACS](https://hacs.xyz/docs/use/)
- A reachable LLM endpoint:

| Backend | Provider URL | API key |
|---------|--------------|---------|
| [Ollama](https://ollama.com) *(recommended)* | `http://<host>:11434/v1` | — |
| LM Studio | `http://<host>:1234/v1` | — |
| llama.cpp server | `http://<host>:8080/v1` | — |
| OpenAI | `https://api.openai.com/v1` | required |
| xAI Grok | `https://api.x.ai/v1` | required |

### Install

[![Open your Home Assistant instance and open this repository in HACS.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=bigbabol1&repository=AI-plugin&category=integration)

1. In **HACS → ⋮ → Custom repositories**, add `https://github.com/bigbabol1/AI-plugin` with category **Integration**. You can also use the button above.
2. Install **AI Plugin**, then **restart Home Assistant**.
3. Add the integration:

   [![Open your Home Assistant instance and start setting up AI Plugin.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=ai_plugin)

4. Go to **Settings → Voice assistants**, open your assistant and set **Conversation agent** to *AI Plugin*.
5. In the same dialog, switch **Prefer handling commands locally** **off**.

> [!IMPORTANT]
> **Keep *Prefer handling commands locally* off.** When it is on, Home Assistant's built-in agent answers every command it understands (on/off, brightness, timers) and AI Plugin never sees those turns. As a result:
> - **Follow-ups break.** After *"turn on the desk lamp"* is handled locally, *"set it to 60%"* reaches the plugin with no idea which lamp *it* is.
> - **The panel's dialog history has gaps.** Locally handled turns are not recorded there.
> - **The plugin's timer handling is bypassed**, including announce mode.
>
> Switching it off costs no speed. The plugin's own shortcut layer already answers plain on/off commands without calling the model, in about 0.01–0.05 s. Your custom sentence triggers keep working either way, because Home Assistant always checks them before any agent.

Every setting can be changed later under **Settings → Devices & services → AI Plugin → Configure**.

## Choosing a model

**Tool-calling quality matters more than any benchmark score.** A model that hedges or asks clarifying questions instead of acting is a poor fit for a home agent, however well it scores elsewhere.

### Recommended for 8 GB of VRAM

| Model | Why | Median turn |
|-------|-----|-------------|
| **`hf.co/unsloth/gemma-4-12B-it-GGUF:IQ4_XS`** | Same Gemma 4 12B at 4 bits. Holds up in long conversations where the 3-bit quant stalls, at the same generation speed. | — |
| **`hf.co/unsloth/gemma-4-12B-it-GGUF:UD-Q3_K_XL`** | The previous recommendation: 0.4 GB smaller and fully in VRAM, but in long voice conversations it can stall on a turn and answer nothing. | ~3.6 s |
| **`qwen3.5:9b`** | Faster, says so when it lacks data, validated against the voice suite | ~2.9 s |

```bash
ollama pull hf.co/unsloth/gemma-4-12B-it-GGUF:IQ4_XS
```

IQ4_XS has not yet been run through the voice suite, so it has no median turn time yet. In the stall tests below it answered cached turns in about a second.

Avoid `granite4.1:8b` and `lfm2.5:8b` on non-English installs. Check `ollama ps` at your real context window. If part of the model runs on the CPU, measure tokens per second before keeping it. On Ollama 0.40 IQ4_XS shows 5 % CPU at a 16K context with no measurable slowdown, but a larger share can multiply latency.

<details>
<summary><b>Benchmark details</b> (RTX 3060 Ti 8 GB, Ollama)</summary>

<br>

Pass counts alone hide *how* a model fails, so these notes separate honest misses from confident fabrications. In a home agent, that difference matters most.

- **Voice suite (July 2026, plugin v0.9.35).** 29 read-only prompts through HA Assist in voice mode, covering clock and sun, room sensors, "which lights are on", inventory, climate, local and named-place weather, web search, bare-noun sanity checks and media.
  - `qwen3.5:9b` scored 93 %, and every miss was an honest one.
  - `qwen3:8b` and `qwen3-abliterated:8b` reached 86–90 % but fabricated answers.
  - `mistral:7b` scored 86 % and `gemma4:e2b` 69 %.
  - Cloud `qwen3.5:397b` (100 %) served as the ceiling.
- **Adversarial tool calling (August 2026).** 10 German edge cases × 3 runs.
  - `gemma-4-12B UD-Q3_K_XL` scored 100 % with exact area names; `qwen3.5:9b` scored 70 %.
  - `granite4.1:8b` and `lfm2.5:8b` corrupted or translated non-English room names.
  - Larger Gemma 4 12B quants (IQ4_XS, Q4_K_M) spilled onto the CPU at a 16K context on the Ollama of the time. See October for IQ4_XS on Ollama 0.40.
- **Multi-turn conversations (August 2026).** 11 German turns × 2 passes on `gemma-4-12B UD-Q3_K_XL`, with every action verified in HA's state history.
  - Ambiguous names, ellipsis, pronouns, two devices in one turn, self-correction and area references all passed. Median turn: 4.5 s.
  - Changing `top_p` or temperature (0.3–1.0), using a 32K window, or enabling schema pruning changed nothing. Raising Max Tokens to 1024 only made failing turns slower.
- **LFM2.5 QAD checkpoints (August 2026).** Very fast, but they did not converge in the plugin's multi-step tool loop.
- **Stalled turns in long conversations (October 2026, Ollama 0.40.4).** Repeated voice requests like "too bright" and "a bit dark in here" in one long conversation sometimes made `UD-Q3_K_XL` produce nothing. With thinking off, it slipped into hidden thinking that never ended. It used all of Max Tokens, returned no text and no tool call, and after ~15 s the user heard the fallback. Five requests captured from real sessions, each in two prompt layouts, plus one reconstructed turn, were replayed 3 times each (11 cases):
  - `UD-Q3_K_XL`: 9 of 33 runs empty.
  - `IQ4_XS`: 0 of 33 empty, all with the right tool (dim, brighten, or a Wikipedia lookup for a trivia question).
  - Generation speed was the same for both: 39 tokens/s on an RTX 3060 Ti.
  - Neither a larger Max Tokens (2048) nor Ollama's built-in Gemma 4 template fixed `UD-Q3_K_XL`. That points to the 3-bit quant: Google's 4-bit QAT build of the same model did not stall either.

</details>

### Recommended settings

| Setting | Value |
|---------|-------|
| Model | `hf.co/unsloth/gemma-4-12B-it-GGUF:IQ4_XS`, or `UD-Q3_K_XL` / `qwen3.5:9b` if it does not fit |
| Temperature | `1.0` for gemma-4-12B (0.3–1.0 made no difference to the actions taken, and 0.3 did not prevent the stalls). `qwen3.5:9b` was benchmarked at 0.2. |
| top_p | `0.4` |
| Context Window | **`16384`** minimum. Stay under ~24 000 on 8 GB with the default KV cache; 32K fits with `OLLAMA_KV_CACHE_TYPE=q8_0`. |
| Max Tokens (`num_predict`) | `512`. Raising it makes failing turns slower, not better. |
| Keep-alive | `30m`, or `-1` on a dedicated GPU |
| Web Search | DuckDuckGo (default), or Tavily/Brave with a key |

## Features in depth

### Control center

Every user gets an **AI Plugin** entry in the sidebar. Administrators see all of it. Other users see the Core page (the model link, the counters and the live feed, where they can delete entries) and the Memory page with only their own saved facts, scheduled items and diary notes, which they can edit, add to or delete. An entry is theirs when it is filed under their login or the person linked to it; facts and notes of unrecognised voices and of conversations with several people stay with the administrators. They do not get the server address, error texts, *Check now*, *Reload plugin*, the feature list, the settings or anyone else's entries, and the server refuses them those commands too.

- **Model link**: whether the model server answers and how fast. *Check now* asks again, *Reload plugin* reloads the integration. On Ollama it also shows the model's size, how much of it is on the GPU, its context and when it unloads.
- **Live feed**: the last 50 turns with the satellite, the reply time, the tools used and any safeguard that changed the reply. Turns an automation's sentence trigger answered show up as *automation*. The last 20 turns are kept in Home Assistant's storage (`.storage/ai_plugin_activity.<entry>`), so the feed still shows them after a restart; the counters start again. The × on an entry deletes it from the feed and from that stored copy.
- **Settings**: every option of the options form, on tabs. Saving reloads the integration, as the options form does. API keys, search keys and MCP tokens are never sent to the page; it shows only whether one is stored. Leave the field empty to keep it, type to replace it, or press *Clear* to remove it.
- **Voices**: enroll a person's voice for [voice recognition](#voice-recognition), or delete it, all of it or only what one satellite recorded.
- **Memory**: saved facts per person (add, edit, forget), diary notes (edit, delete) and alarms, reminders and scheduled actions (cancel).
- **MCP servers**: add, edit or remove servers in place.

Switch it off with *Show AI Plugin in the sidebar* under Configure → Advanced.

The integration's device also carries six diagnostic entities: **Last reply time**, **Turns**, **Safeguard triggers**, **Next alarm**, **Model server** (connectivity) and **Model loaded** (Ollama only). None of them is exposed to Assist.

### Follow-up listening

After a spoken reply, the satellite can reopen its microphone so you can answer without the wake word. **Listen for a follow-up after voice replies** has three modes:

| Mode | Behaviour |
|------|-----------|
| **Always** *(default)* | The microphone reopens after every reply. |
| **Let the AI decide** | The microphone reopens only when the reply **ends with a question**. "Which room do you mean?" keeps listening. "The kitchen light is on." ends the turn. |
| **Never** | Every turn ends after the reply. |

In *Let the AI decide*, the question mark *is* the model's decision. This is the same signal Home Assistant's built-in LLM agents use. The voice prompt gains one rule: ask only when an answer is needed (a missing detail, a choice, a confirmation), and never close with filler like "Anything else?". So the setting adds no extra tool call or round trip, and it works with streaming.

In every mode, the conversation still ends on a close phrase (*"thanks"*, *"bye"*, *"das war's"*, …), on a detected self-echo, and after a run of rapid chained turns.

<details>
<summary><b>Satellites that play replies on a separate speaker</b></summary>

<br>

A satellite that routes its reply audio to an external media player (Google/Cast, *Mic to MediaPlayer*) can hear its own TTS and treat it as a new turn. That is an acoustic feedback loop: the assistant talks to itself. Three tools address it:

- **Self-echo filter** (Advanced → *Ignore the satellite hearing its own reply*, on by default). The plugin remembers what it just said on each device and silently drops any incoming voice turn that replays it: 70 % of the turn's word pairs, in order, within 30 s. A recognizable command or a bare "yes" is never dropped. The session stays open, so real follow-ups still work. This is the recommended fix.
- **Quiet gap before listening again.** Above 0 s, the plugin reopens the microphone itself once the reply has finished playing in the room, instead of when the satellite's own playback ends. With Mic to MediaPlayer installed, this applies only to the satellites it routes to another speaker; the others listen again by themselves, which is quicker.
- **Force-end conversations on these satellites** (device list). A blunter guard that ends the session after one turn on the listed devices. Use it if STT garbles the echo too much for the filter to catch it.

</details>

### Voice recognition

The assistant can tell who is speaking on a voice turn, so each person has their own memory: *"What's my favourite colour?"* gets your answer, not your partner's. It also decides whose phone *"Where is my phone?"* rings and who *"my wife"* is.

**Switch it on** under **Configure → Voice recognition → Settings → Recognise voices**. Then teach it each voice, either by saying *"Learn my voice, I am Anna"* to a satellite, or under **Voice recognition → Enroll a voice**. The satellite asks eight short questions; answer each in a full sentence. Nothing said during enrollment is carried out as a command, and *"stop"* ends it early. Voices are linked to Home Assistant's people, so add them under **Settings → People** first.

**How it works.**
- It runs entirely inside Home Assistant, on NumPy. Nothing is sent anywhere, and no add-on is needed.
- The first time it is switched on, it downloads the voice model once (about 13 MB, NVIDIA TitaNet-small, Apache-2.0, from this repository's [`voice_model/`](voice_model/) folder) and checks it against pinned SHA-256 digests.
- This integration's Assist pipelines are switched to a speech-to-text pass-through. It hands the audio to your speech-to-text engine unchanged and keeps a copy in memory for 30 seconds. Turning the feature off switches the pipelines back.
- The fingerprint is computed while you are still speaking, so it adds no delay. It is used on turns that reach the AI and by [Find my phone](#find-my-phone). Home Assistant's own commands and the plugin's other shortcuts don't need it.
- A turn from the app signed in as someone's own account belongs to that person, and the voice is not checked. A shared login that no person is linked to, such as a wall tablet signed in as "Tablet", names no one, so a spoken turn there is recognised by voice like one from a satellite. Typed messages on it stay as before.
- Only voice fingerprints are stored, never audio.

**When it names someone.** A person is named only when their score clears **Minimum match score** (default `0.35`) and beats the next person by **Minimum lead** (default `0.10`). It compares against samples recorded on the same kind of microphone first, because a bathroom satellite sounds very different from a ReSpeaker. A voice that matches no one closely enough is treated as unknown: it can still use the shared memory but cannot save to it, and the assistant says it could not tell who is speaking this time.

**For better recognition**, enroll on each type of satellite you use. A voice enrolled only in the kitchen is recognised less often in the bathroom.

**After moving a satellite or putting it in a new case**, it sounds different and its old samples stop matching. Delete only the samples that satellite recorded, under **Voice recognition → Delete voice samples** or with the × next to it on the panel's Voices page, then enroll again there. The other satellites keep their samples.

> [!IMPORTANT]
> Voice recognition is a convenience, not a security feature. It never authorises actions, and a similar voice or a recording can be taken for someone else.

### Alarms, reminders and things to do later

Timers count down a length of time and only ring. These are for a clock time, and they are stored, so a restart does not lose them.

| You say | What happens |
|---|---|
| *"Set an alarm for 6:30 on Friday"*, *"Wake me up at 7"*, *"…every weekday"* | Speaks on this satellite every 10 seconds for up to 3 minutes: "Your alarm is ringing.", or what it is for if you said so ("Time to wake up", "The pasta is ready") |
| *"Stop"*, *"Snooze"*, *"Snooze for 5 minutes"* (while it rings) | Ends it, or rings again in 9 or 5 minutes |
| *"Remind me to take out the trash tomorrow at 6"* | Spoken once here, and sent to your phone if the assistant knows who you are |
| *"Tell me when the washing machine is done"*, *"Let me know when the kitchen window opens"*, *"Tell me when the bedroom drops below 18 degrees"* | Said once here, and sent to your phone. Works for devices exposed to Assist that report it: a remaining time or a status for "done", else on/off, open/closed, locked/unlocked, or a number above or below a mark |
| *"How does the print look?"*, *"Is there a parcel at the front door?"* | Takes one picture with a camera exposed to Assist and answers from it. Needs a model that can see pictures. The picture goes to your model's server, also when that is in the cloud, and is not kept |
| *"Turn off the lights in 30 minutes"*, *"At 10 dim the lights"* | Runs then as if you had just said it, in the same room |
| *"What alarms do I have?"*, *"Cancel my alarm"* | Lists or cancels alarms, reminders and scheduled actions |

- An alarm or reminder can go to another room: *"Set an alarm for 7 in the bedroom"*. That room needs a satellite.
- If Home Assistant was down when something came due, an alarm or action still runs if it is less than 10 minutes late, and a reminder if it is less than 24 hours late. After that it is dropped and logged, so a light never switches off hours later.
- A reminder that nothing could play or receive is left as a Home Assistant notification.
- Repeats are `daily`, `weekdays`, `weekends`, `weekly` and `biweekly`.

### Messages and moving music

| You say | What happens |
|---|---|
| *"Tell Anna dinner is ready"*, *"Send Anna a message that I am late"* | A notification on Anna's phone, with your name if the assistant knows who you are |
| *"Tell the kitchen dinner is ready"* | Spoken on the satellite in that room |
| *"Tell everyone dinner is ready"* | Home Assistant's own broadcast to every satellite |
| *"Remind Anna to buy milk at 5"* | The reminder goes to Anna's phone, or is spoken here if she has none |
| *"Move the music to the bedroom"*, *"Take this to the kitchen"* | What is playing moves to that room. Needs Music Assistant |
| *"Play Radio Eins"*, *"Play RTL radio"* | The station, found through Music Assistant's radio search. *"Play radio"* alone asks which station |
| *"Play jazz on all speakers"* | Plays on the Music Assistant speaker or group with that name or alias, even one in no room |

*"Play some music"* with nothing named plays from the taste you saved (*"Remember that I like jazz and soul"*): a different playlist each time, shuffled. With none saved, it asks what you would like to hear.

While a satellite listens, speakers playing in its room go down to 20% of their volume, so it can tell your voice from the music. They come back as soon as it has your words. This follows the satellite's state, so it should work on any satellite, though it has only been used with Mic to MediaPlayer so far. A *"turn it down"* changes the volume by 10 points.

With voice recognition on, music that wakes a satellite by mistake gets no answer: a word or two transcribed from at least 6 seconds of audio, not a command, in a voice that matches nobody, with music playing in the room. Lyrics that come out as a full sentence still get an answer.

Talk in the room that wakes a satellite by mistake (the TV, or people talking to each other) gets no answer either, and the microphone is not reopened: a spoken turn of ten words or more (six, in two sentences or more) that asks nothing, tells the assistant to do nothing and mentions nothing it looks after. A shorter one (*"Little white flowers on it."*) is dropped only when, on top of that, it greets or thanks nobody, names no room or device of your home, comes more than two minutes after the last turn on that satellite, and the model then finds nothing to do with it (calls no tool). Its reply is never spoken and the turn is not kept in the conversation. A short overheard question cannot be told from a real one and is still answered. Typed turns are never dropped. The words that show a turn is meant for the assistant are in all seven languages, and every language's words count on every pipeline.

### Calendar entries

*"Put the dentist on my calendar for Friday at 10"* adds an event, one hour long unless you say otherwise, or all day if you give no time. A birthday repeats every year on its own, and *"every week"* or *"every month"* works too. A one-off date that has already passed is refused rather than added out of sight. It only uses calendars that are **exposed to Assist** and accept new events, such as a Local Calendar. If none qualifies it says so.

**Each person's own calendar.** Give every person a calendar with their name in it ("Anna's", "Annas Kalender") and expose it to Assist. An event then goes into the calendar of whoever is speaking, known by [voice](#voice-recognition) or by their Home Assistant login. A calendar named in the request wins: *"Put it in Ben's calendar"*. When it is not clear who is speaking, it asks which calendar. *"What's on my calendar?"* leaves out the other people's, and an event in someone else's calendar is never removed without asking first.

*"What's on tomorrow?"*, *"Do I have anything on Friday?"* or *"What's on this week?"* reads the calendars exposed to Assist for whole days, so tomorrow's events are not mixed up with today's, and each event comes with its own day and time. With several calendars, each event says which calendar it is in; *"What's on my work calendar today?"* reads only that one. Events that are already over today are marked as such. With **Calendar entries** switched off under Configure → **Tools**, Home Assistant's own calendar reading is used instead.

### Find my phone

*"Where is my phone?"*, *"Ring my phone"*, *"Wo ist mein Handy?"*, or *"Where is Anna's phone?"* rings the phone through the Home Assistant Companion app, in all seven languages.

- **Android** speaks a short line on the alarm channel at full volume. It plays on silent, and the phone's volume is restored afterwards.
- **iPhone** gets a critical alert, the only sound an iPhone plays on mute. Allow **Critical Alerts** for the Home Assistant app in the iPhone's notification settings.
- The phone rings three times, six seconds apart. The first ring is sent before the reply, so a failed push is reported instead of announced.
- **Whose phone.** *"My phone"* means the phone of the speaker recognised by [voice recognition](#voice-recognition), or of the logged-in user in the app. A named person (*"Anna's phone"*) is found by name. If the speaker is unknown and the home has more than one phone, the assistant asks whose.
- **Which phones.** A phone can ring when it runs the Companion app and its device tracker belongs to a person. The plugin finds it through Home Assistant's own links, so nothing has to be exposed to Assist.
- If Home Assistant last placed the phone away from home, the reply says where.

### Where people are

*"Where's my wife?"*, *"Is Anna home?"* and *"Who is home?"* are answered from Home Assistant's **person** entities that are exposed to Assist. *"My wife"* or *"my husband"* is resolved through the speaker's saved facts, so tell it once: *"Remember that my wife is Anna."*

The answer is *at home*, *away*, or the name of the zone the person is in. When someone is away, the reply adds their last street address only if the Companion app's **Geocoded location** sensor on their phone is exposed too. Exposing a person tells the assistant whether they are home, not where they are.

### Voice timers

Timers are first-class tools: `start_timer`, `cancel_timer`, `pause_timer`, `unpause_timer`, `increase_timer`, `decrease_timer` and `timer_status`. A deterministic safety net treats the spoken utterance as the ground truth for the duration, so "10 seconds" never becomes 10 minutes, even if the model fills a slot wrongly.

- **Default.** HA sends the timer to the satellite, which shows the countdown and plays its ring locally. This needs timer-capable firmware, which HA Voice PE and current ESPHome satellites have.
- **Announce mode** (Advanced → *Announce timers instead of on-device ring*). HA's TimerManager calls the plugin back when the timer expires. The plugin then plays a localized announcement ("Timer pasta is up.") through `mic_to_mediaplayer.announce` if that integration is installed, and `assist_satellite.announce` otherwise. It works on **any** device, including satellites whose own speaker is silenced or that have no timer firmware.
  - Trade-off: no countdown LEDs and no local ring.
  - Like all HA voice timers, these do not survive an HA restart.
- **Timers set on a phone.** A phone cannot ring a voice timer, so a timer set in the Companion app always goes the announce-mode way, whatever the setting. When it runs out it arrives on that phone as a notification, and is also announced on the speaker chosen under Advanced → *Speaker for timers set on a phone*: a satellite speaks in its own Assist voice, a media player in your preferred assistant's voice.

Every running and paused timer shows on the **Timers** card of the AI Plugin sidebar page, counting down, with its satellite and room, and a button to pause, resume or cancel it. Home Assistant 2026.12 keeps timers in two places, its timer manager and each satellite's timer list; the card and the timer tools cover both, and work on older versions too. Every user sees the card, because a timer belongs to a satellite rather than a person.

### Long-term memory

The assistant remembers facts across conversations and across restarts:

- *"Remember that I take my coffee black."* → `remember`
- *"What did I tell you about my coffee?"* → answered from memory
- *"Forget that I take my coffee black."* → `forget`

**Recall is usually free.** Saved facts are loaded into a `[USER FACTS]` block at the start of every turn. That block is a late, cache-stable system message, so the model answers "what's my…" questions without a tool round trip, and each round trip is a full extra generation pass on a small model.

**Per-user and plain text.** Facts are stored at `<config>/.ai_plugin_memory_<user_id>.json`, one file per HA user (`…_anonymous.json` for unauthenticated turns). The files are readable, so don't ask it to remember secrets.

**Per person on satellites.** Voice turns from a satellite carry no HA user. With [voice recognition](#voice-recognition) on, a recognised speaker uses their own facts: the file of the HA user linked to their person, or one named after the person. When voice recognition is on but recognises no one, `remember` and `forget` refuse and say nothing was saved, so a fact never lands in a store that belongs to nobody.

**Preferences apply everywhere.** A saved preference such as *"always use metric units"* applies to every answer, whatever the topic, not only to questions about you.

**Bring your own memory.** Turn off *Long-term memory* under Memory to remove the three tools, the `[USER FACTS]` block and the memory rules from the prompt, for example when an MCP server provides the memory. Saved facts stay on disk and return when you turn it on again. With voice recognition on, the assistant still knows who is speaking, but nothing is stored per person.

**`forget` won't delete the wrong fact.** It removes by the fact's number first and falls back to a fuzzy match. If the fact isn't stored, it says so instead of guessing.

### Remembering earlier conversations

Home Assistant keeps a conversation for a few minutes and only on the device it started on. The diary keeps what was talked about across devices, restarts and days:

- *"What should I cook tonight?"* in the app, then twenty minutes later on a satellite: *"About the stir-fry you suggested, how do I start?"* → answered from the earlier conversation
- *"Which film did I pick last weekend?"* → *"Arrival."*

**How it works.** Ten minutes after a conversation goes quiet, the model writes up to three short notes about it: what was asked and the details it gave, such as steps, amounts, names, places and plans. Device commands, greetings and small talk are left out. On later turns that are not device commands, the three notes closest to what was said are added to the prompt, marked as notes that may have nothing to do with it, and the model decides whether one fits. In replay on gemma-4-12B, unrelated turns never brought up a note (0 of 50) and tool calls were unchanged, while follow-ups were answered from the right note 104 of 110 times when it was attached.

**Search.** Notes are found by meaning, in any of the plugin's languages: an English question finds a German note. The search model, a cut-down [potion-multilingual-128M](https://huggingface.co/minishlab/potion-multilingual-128M) (MIT, about 40 MB, see `memory_model/`), is downloaded once and runs inside Home Assistant in well under a millisecond per turn. Until it is there, notes are found by their words.

**Whose notes.** Each note records whose conversation it was: the person recognised by [voice](#voice-recognition), or the person signed in to the app. With *Share conversations between people* off (the default), everyone is shown only their own notes and those of voices that were not recognised. With it on, everyone's notes can come up in every conversation, always marked with whose conversation it was.

**Privacy.** Notes stay in `<config>/.storage/ai_plugin_diary.<entry>` and are deleted after *Keep diary notes for* days (default 30). *"Forget our conversations"* deletes the speaker's own notes. Turning the diary off stops writing and recalling; notes still within their days come back when it is turned on again.

### Switching built-in features off

Configure → **Tools** lists what the assistant does itself besides controlling devices: timers, alarms and reminders, calendar entries, messages, announcements, moving music, finding a phone and looking through a camera. All are on by default. Switch one off if your home already does it another way, for example with a script exposed to Assist or an MCP server. Its tools and prompt rules go, its shortcuts stand down, and a tool of the same name on an MCP server gets the call. With announcements off, Home Assistant's own `HassBroadcast` is left out too, so your own announcement script is the one the model sees. When the model says it did something and only one of your own tools ran, the reply is believed: no "I haven't changed anything" over it, and no retry that would set a second alarm. Alarms and reminders already set still ring after the switch.

### AI Tasks for automations

The integration provides an `ai_task` entity, so automations and scripts can use the same model:

```yaml
action: ai_task.generate_data
data:
  task_name: morning summary
  instructions: Summarize today's calendar in two sentences.
  entity_id: ai_task.ai_plugin
```

With a `structure` schema, the model returns matching JSON. Code fences are tolerated, and invalid JSON raises a clear error instead of returning garbage.

### Web search

| Backend | Cost | API key | Notes |
|---------|------|---------|-------|
| **DuckDuckGo** *(default)* | Free | none | Zero config. Can be rate-limited. Ambiguous place names are disambiguated with your city and country. |
| Brave Search | Free tier / paid | [api.search.brave.com](https://api.search.brave.com/app/) | Reliable |
| Tavily | Free tier / paid | [tavily.com](https://tavily.com/) | Best quality, AI-optimized |
| SearXNG | Free (self-hosted) | instance URL | Full control, no third-party traffic |

To read one specific page, the model uses `browse_url`. It fetches through **Jina Reader** (`r.jina.ai`), so that URL is sent to a third party. Apart from your chosen search backend, this is the only outbound connection the integration makes.

### MCP servers

Home Assistant's own tools (`HassTurnOn`, `HassClimateSetTemperature`, `GetLiveContext`, exposed scripts, to-do lists, calendar reads) are built in. They are the tools Home Assistant's MCP server offers, called inside Home Assistant the way its own conversation agents call them, so the *Model Context Protocol Server* integration and a long-lived token are not needed. Each call also knows which satellite and which person it is for. If that integration is set up, its choice of APIs and its read-only switch are used. A configured server pointing at this Home Assistant's own MCP server is skipped (the MCP list marks it as not used) and can be removed.

You can add any other MCP tool server over HTTP or stdio. Presets are included for time, fetch, SQLite and more. Tool calls are capped at 15 s, so a hung server cannot stall a voice reply.

## How it stays fast

On a 7–12B model, latency is won or lost in three places:

1. **Skip the LLM when possible.** The shortcut layer handles clock time, sunrise and sunset, "temperature in the bedroom", single-device on/off, covers, media transport, volume and mute. It calls HA registries and services directly, in all seven languages. Misses and anything ambiguous fall through to the LLM; the shortcut never guesses.
2. **Reuse Ollama's prompt prefix cache.** The system prompt and tool list stay byte-stable across turns. Volatile context (`[CURRENT TIME]`, `[USER FACTS]`, `[LAST ACTION]`) goes in a late message, so each request pre-fills only the new tail, not the whole 3–6K-token prompt. When that head changes (a restart, a tool added), the model server reads it in while nobody is talking, so the next voice question does not wait for it. This works on Ollama and on llama.cpp, LM Studio, vLLM and MLX servers on your own network; see *Read the voice prompt in ahead*.
3. **Speak before generation finishes.** Replies stream sentence by sentence into HA's chat log. Each sentence passes the same cleanup as the final reply, and the last sentence is held back. Streaming switches off on any turn where a verifier might still rewrite the reply.

<details>
<summary><b>Ollama tuning notes</b></summary>

<br>

- **Context window: one number.** The plugin uses Ollama's native `/api/chat` and sends `num_ctx` on every request. The *Context Window* setting therefore sets both the plugin's token budget and the context Ollama loads the model with. No Modelfile changes are needed.
- **Temperature.** If a model asks clarifying questions instead of acting, lower it to 0.1–0.3.
- **Reasoning models** (qwen3, deepseek-r1). The plugin sends `think: false` so answers land in `content`. Requires Ollama 0.20+.
- **Keep-alive.** By default Ollama unloads a model after 5 minutes idle. On 8 GB, reloading a 6.5 GB model takes **~16 s**. Set *Ollama keep-alive* (`30m`, `24h`, or `-1`); it is sent per request and needs no server configuration.

</details>

## Configuration reference

| Option | Default | What it does |
|--------|---------|--------------|
| System prompt | persona template | Appended to the built-in prompt (never replaces it) |
| Context Window | `16384` | Token budget **and** Ollama `num_ctx` |
| Summarization | on | Condenses old turns in the background near the limit |
| Voice mode | off | Forces the compact voice prompt, even for text |
| Listen for a follow-up | Always | Always / Let the AI decide / Never (see [Follow-up listening](#follow-up-listening)) |
| Quiet gap before listening again | `0` s | Above 0, the plugin reopens the microphone itself once the room is quiet |
| Enable thinking | off | Lets reasoning models emit chain-of-thought (slower; disables streaming) |
| Max tool iterations | `10` | Cap on LLM↔tool round trips per turn (1–25); a higher limit can make responses slower |
| Tool call limit question | empty | What is said after the partial answer when the cap is hit. Empty uses a translated question; custom text applies to all languages. End it with `?` so *Let the AI decide* reopens the microphone |
| Timeout | `30` s | Per LLM call. MCP tools have their own 15 s cap. |
| Temperature / top_p / Max tokens | unset | Sampling. 1.0 / 0.4 / 512 recommended for gemma-4-12B. |
| Ollama keep-alive | unset | Keeps the model in VRAM between requests |
| Read the voice prompt in ahead | Ollama and servers on your network | After the voice prompt or tool list changed, the server reads it in while nobody talks: one request with a one-word reply. Not sent to Ollama's cloud or other internet services unless set to *Always*. |
| Prune tool schemas | off | Per-message schema pruning. Defeats the prefix cache, so leave it off. |
| Announce timers | off | Timer completions play on a media player instead of the on-device ring |
| Speaker for timers set on a phone | empty | A satellite or media player that also announces a timer set in the Companion app |
| Long-term memory | on | `remember` / `recall` / `forget` and the saved facts. Off if you bring your own memory; saved facts are kept (see [Long-term memory](#long-term-memory)) |
| Remember a satellite's conversation | `15` min | How long a satellite keeps its conversation between turns (0–360). 0 starts over with each new Home Assistant conversation |
| Remember earlier conversations | on | The diary (see [Remembering earlier conversations](#remembering-earlier-conversations)) |
| Keep diary notes for | `30` days | Older notes are deleted |
| Share conversations between people | off | Off: each person sees their own notes and those of unrecognised voices |
| Tools | all on | Timers, alarms and reminders, calendar, messages, announcements, moving music, find my phone, new lists, camera, each one on or off (see [Switching built-in features off](#switching-built-in-features-off)) |
| Recognise voices | off | Speaker recognition for per-person memory (see [Voice recognition](#voice-recognition)) |
| Allow starting enrollment by voice | on | "Learn my voice, I am Anna" starts enrollment on that satellite |
| Minimum match score | `0.35` | Higher means fewer wrong names and more "unknown" |
| Minimum lead over the next person | `0.10` | How clearly the best match must beat the second |
| Ignore the satellite hearing its own reply | on | Self-echo filter |
| Use Home Assistant Assist when the model server is down | on | A turn the model server cannot take goes to Home Assistant's built-in Assist agent; for a minute after that, turns go there directly |
| Force-end conversations on these satellites | none | Feedback-loop guard for setups with TTS on a separate speaker |
| Location bias | on | Scopes "near me" searches to your home (fails open) |
| Location entity | unset | Live location source instead of HA's home coordinates |

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| "Cannot connect" during setup | The Provider URL must end in `/v1` and be reachable from the HA host. |
| "Model reports no tool-calling capability" | The config flow checked Ollama's `/api/show`. Pick a tool-capable model. |
| Model asks questions instead of acting | Lower the temperature to 0.1–0.3, or use a stronger tool-calling model. |
| Slow first reply after a quiet period | Set **Ollama keep-alive**. |
| Replies don't start speaking early | Streaming needs the Ollama backend and a streaming-capable TTS engine. Other setups get the full reply at once. |
| Answers sound like Home Assistant's own Assist ("Sorry, I couldn't understand that") | The model server was unreachable, so Assist answered. Check that Ollama is running; the plugin tries the server again after a minute |
| *Let the AI decide* listens after every reply | The model is closing with filler questions. Add "Do not end with a question unless you need an answer" to the system prompt, or try a stronger model. |
| The assistant answers itself in a loop | Replies are playing on a separate speaker. See [Follow-up listening](#follow-up-listening). |
| Timer LEDs count down but there's no sound | The ring plays on the satellite's own speaker. Enable **Announce timers**. |
| Empty replies from reasoning models | Upgrade Ollama to 0.20+. |
| My voice is often not recognised | Enroll again on that type of satellite: samples from the same kind of microphone count first. If it still misses, lower **Minimum match score** a little. |
| The iPhone shows the find-my-phone notification but makes no sound | Allow **Critical Alerts** for the Home Assistant app in the iPhone's notification settings. |
| *"Set it to 60%"* changes the wrong lights, or turns are missing from the panel's dialog history | Switch **Prefer handling commands locally** off in the voice assistant. See [Install](#install). |
| "Where is Anna?" says it has no information | Expose Anna's **person** entity to Assist. For a street address when she is away, also expose her phone's *Geocoded location* sensor. |

## Development

```bash
python -m venv .venv && .venv/bin/pip install -r requirements_test.txt
.venv/bin/python -m pytest
```

The unit suite runs against stubbed Home Assistant modules, so no HA install is needed. The suite mocks every LLM call. **`tests/eval/`** measures the real thing: it drives a live install through `/api/conversation/process`, scores replies against per-prompt rubrics, checks actions against live entity state, and reports pass rates and latency percentiles. See [`tests/eval/README.md`](tests/eval/README.md).

**Adding a language** means one YAML file: copy `i18n/en.yaml`, translate it, and open a PR. See [`i18n/CONTRIBUTING.md`](custom_components/ai_plugin/i18n/CONTRIBUTING.md).

## License

[PolyForm Noncommercial 1.0.0](LICENSE). Free to use, change and share for any
noncommercial purpose: your own home, hobby projects, study, research, and charities, schools or
public bodies. Commercial use, including selling it or bundling it into a paid product or service,
needs a separate license; open an issue to ask. Contributions are accepted under the same terms.

The optional voice-recognition model in [`voice_model/`](voice_model/) is NVIDIA TitaNet-small under the
Apache License 2.0, not PolyForm; see [voice_model/README.md](voice_model/README.md).

Release history is in [CHANGELOG.md](CHANGELOG.md).
