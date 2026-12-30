# Changelog

All notable changes to AI Plugin are documented in this file.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)

## v1.7.1

### Fixed

- **Broadcasts played on the satellites' own speakers only.** Home Assistant 2026.12 renamed its
  broadcast tool, so the message no longer went to other speakers set up for their replies. A room
  or a floor can now be named too: "announce upstairs that dinner is ready".
- **A reminder every two weeks did not say which week.** Less than a week before it was due, the
  list gave only the weekday, so it was read out as "biweekly on Saturdays". It now comes with
  its next date: "every two weeks starting on January 2nd at 9:00".
- **"When is my scan?" said there was none, with a reminder set for it.** Only the calendar was
  read. Reminders are now always given along with it: those due on the days asked about, or all
  of them when the question names no day.
- **"When is the dentist?" looks a month ahead at once.** The model used to read today, then a
  week, and could give up before the day the appointment was on.
- **"Do I have anything on Saturday?", asked on a Sunday, read the day before.** A weekday now
  means the coming one, also when adding or cancelling an event, unless the question is about a
  day gone by ("what did I have on Saturday").
- **"When did I last go to the hairdresser?" got no answer, with the visit in the calendar.** The
  calendar was not looked at, or only from today on. The past year is now read, latest first.
- **"What did I do last week?" read the coming week.** Last week, last weekend and last month are
  now taken as said.
- **The diary kept follow-up questions about reminders and the calendar.** "What time is the
  scan?" became a note without a date, which was then read back instead of looking it up.
- **A restart could write the last conversation into the diary a second time.**
- **"Set the heating to comfort in all rooms" did nothing and was confirmed.** Thermostats could
  only be switched between modes such as heat and off. Comfort and eco now work, for one room or
  all of them, also with "except the kitchen".
- **"Turn on the heating" was confirmed when it was on already and nothing got warmer.** The
  assistant now says that the rooms have reached their target, and offers comfort.

## v1.7.0

### Fixed

- **Rooms and devices named in another language.** In a home with English names, "Schalte die
  Kaffeemaschine ein" was given up after one search, and "the light in the garage" switched the
  garden on when there was no garage. An unknown room now gets the list of real rooms and the
  instruction not to take a different one; a device not found is searched once more, translated.
- **"The light is off" when it was not.** Asked for two things at once ("turn the office light
  off and tell me how warm it is"), the assistant confirmed a switch that had failed. A failed
  change is now recorded as failed, shown to the model last, and a confirmation of it is replaced.
- **"I'll play some music for you", and silence.** "Play the music I love. Do you know who I
  am?" got that answer with no music started: a question in the same sentence made the model
  answer and forget to act. Such a reply is now noticed before it is spoken, and the music is
  asked for once more; if that fails too, the assistant says it could not do it.
- **Music turned down twice.** With Mic to MediaPlayer set to lower its speaker while you talk,
  both lowered the same speaker, and this plugin turned it back up as soon as you stopped
  talking, before the answer. A speaker that Mic to MediaPlayer lowers for that satellite is now
  left to it; every other speaker in the room is still lowered here.
- **A reminder more than a week away was read out as "this Saturday".** The date now comes before
  the weekday in what the model reads, so it is said with the date.
- **"How much longer is the printer running?" got "I can't see that".** It worked when the
  question was taken as one about a timer, but not when the device was looked up instead. A
  lookup for such a question now starts with the device's remaining time, if an exposed sensor
  has it.
- **Less work on every state change.** Each state change in the home was handed to a worker
  thread just to see whether an entity had been added or removed, which could also log "Executor
  shutdown has been called" while Home Assistant stopped. It is now checked directly.

### Changed

- **At the tool call limit the assistant asks whether to go on.** The bracketed "[Note: reached
  tool call limit …]", which satellites read aloud, is replaced by "I haven't finished yet. Would
  you like me to keep trying?" (in all seven languages), said last, so *Let the AI decide* reopens
  the microphone. Once the limit is hit no further tool runs that turn, and an older reminder or
  alarm that the new one may replace is kept rather than cancelled; the reply says both may go
  off. A "yes" continues from the conversation history, not from the exact point it stopped.
  Thanks to Isaac Finnegan (#8).
- **The tool call limit can be raised to 25** (it was 10; the default stays 10). A higher limit
  can make replies slower.

### Added

- **"Tell me when the printer is done."** A reminder can wait for a device instead of a time: when
  it is finished, on or off, open or closed, locked or unlocked, or when a number goes above or
  below a mark. It is said once on the satellite you asked, sent to your phone, and survives a
  restart; "Tell Anna when the washer is done" goes to Anna's phone. Only devices exposed to
  Assist are watched. If none reports the event, the assistant says so instead of promising it,
  and "I'll let you know when …" with nothing set is replaced by the truth. Listed and cancelled
  with the other reminders; one never needed lapses after 30 days.
- **"How does the print look?"** The assistant can take a picture with a camera exposed to Assist
  and answer from what it sees. It needs a model that can see pictures. A picture is taken only
  for a question that needs one, goes to your model's server (also when that is in the cloud) and
  is not kept. Asked about a place no camera shows, it says so. Can be switched off under
  Configure → Tools.
- **Tool call limit question** (Advanced option `tool_limit_text`): your own wording for that
  question. Empty keeps the translated one; your text is used in every language. End it with a
  question mark so the microphone reopens. (#8)

## v1.6.2

### Fixed

- **"Learn my voice" asks who is speaking.** Said without a name, it took the person last
  recognised on that satellite and saved the answers as their voice, also when someone
  else was speaking. In a home of two or more it now always asks. While the questions are
  running, "I'm Anna", "I'm not Ben" or "Learn my voice, I'm Anna" starts over for the
  right person and takes the answers saved so far back out; they were kept as one more
  answer before.

- **No 3-second pause before listening again on a satellite's own speaker.** *Quiet gap
  before listening again* is meant for replies played on another speaker, but held back
  every satellite. One that Mic to MediaPlayer does not route now listens again as soon as
  its own reply ends. Without Mic to MediaPlayer the setting still applies to all.

## v1.6.1

### Added

- **Each person's own calendar.** With one calendar exposed, everyone's events went into it,
  whoever was speaking; with several, it asked every time. A calendar with a person's name
  in it ("Anna's", "Annas Kalender") is now theirs: new events go into the speaker's
  (known by voice or login), unless the request names another, and an unknown speaker is
  asked. "What's on my calendar?" leaves out the other people's, and an event in someone
  else's calendar is only removed after asking.

- **Share saved facts between people** (Configure -> Memory, off by default). Each
  person's facts were only ever shown to that person, so "what do you know about Anna?"
  found nothing when someone else asked, or when the voice was not recognised. With the
  option on, the facts of everyone else in the home come along in every conversation,
  under each person's name, and recall lists them too. They are read-only there: each
  person can still only change or remove their own. Guests can hear them as well.

- **Delete one satellite's voice samples.** Deleting a voice removed every sample of that
  person. A satellite moved to another room or put in a new case sounds different, and
  its old samples stop matching. Now **Voice recognition → Delete voice samples** lists
  each satellite's samples on their own next to the whole voice, and the panel's Voices
  page has a × next to each satellite. The other satellites keep their samples.

### Fixed

- **Deleting an event takes more than one shared word.** "Delete the yoga class" could
  remove "Cooking class" when no yoga class was there. An event that matches only partly is
  now asked about first.

- **"Learn my voice": the name answer is matched in code.** When the assistant asked
  "which of these are you?", the answer went to the model; a misheard name ("I'm armed"
  for "Arne") got "I didn't quite catch that", and every later "learn my voice" the same
  reply. Now the next answer on that satellite, within two minutes, is matched to a person
  in code, and a short answer naming nobody is asked once more with the names. A weak name
  match must also start with the same letter, so "Learn my voice" no longer counts as a
  name. "Learn my voice" itself (in all seven languages, optionally with "I'm <name>") now
  starts the enrollment in code too: in a conversation where it had failed before, the
  model asked "Are you … or …?" again without calling the tool.

- **No web search about someone who lives here.** "What do you know about Anna?" with
  no tool call counted as a question for the web, so a forced search for "Anna" replaced
  the answer the model had given from her saved facts. A question naming a person of the
  home is no longer searched by force.

- **"Back to the schedule" works on thermostats without an auto mode.** Some keep their
  schedule in a preset instead, and were refused with "no auto mode". The schedule preset
  is now chosen there, or "none", which ends a manual temperature.

- **No late "One second." after a light has changed.** With a slow model the wait line
  could be heard only after the lamp had already dimmed. A device command, or a turn that
  has already changed a device, no longer gets it; look-ups still do.

### Changed

- **Faster turns after a long conversation.** The summary of a long conversation was
  written in the background but held the conversation, so the next turn waited for it
  (7 s on a slow model). Any new turn now stops a summary still being written; it is
  written again after that turn, and turns added meanwhile are kept. The checks that run
  the model a second time (a forced web search, a state or name look-up, a command for
  later) now send the same tool list as the turn, so the model's prompt cache still holds
  instead of reading the whole conversation in again (11,700 tokens, 7.9 s); a device
  action called in such a step is refused in code instead.

- **Saved facts name the person.** In a home of two or more, "the user likes pop" did not
  say whose fact it was. A fact saved for a recognised speaker (or the signed-in person)
  now says their first name: "the user" becomes the name in any language, and in English
  "I like tea" becomes "Anna likes tea", "my" becomes "Anna's". Facts saved earlier are
  left as they are; they can be edited on the sidebar page.

## v1.6.0

### Heads-up when updating

- **Conversations are now stored between restarts.** Their recent text is written to Home
  Assistant's storage folder (like the diary notes) so a conversation goes on after a
  settings save or a restart; one idle for 6 hours is dropped (see Added).
- **"One second." can now also play while the model thinks**, not only during a web
  look-up: on a voice satellite, when the model has not answered after 2 seconds (see
  Added). To keep the old behaviour as far as possible raise *Wait line after (seconds)*,
  or set it to 0 to switch the line off.

### Added

- **A Timers card on the sidebar page.** Voice timers have no entity in Home Assistant, so
  nothing showed them. The card lists every running and paused timer, soonest first, with
  its time left counting down, what it was set for, its satellite and room, and buttons to
  pause, resume or cancel it. Every user sees it.
- **The wait line can be set in the options, and also covers a slow model.** "One second."
  played only when a web look-up was still running after 2 seconds. It now also plays when
  the model itself has not answered after that long, which is when a voice question
  otherwise meets silence. Two Advanced options set it: *Wait line after (seconds)*
  (default 2, 0 turns the line off) and *Wait line wording* (empty keeps the translated
  line). It is still said at most once per turn, never on typed requests or on a command
  that comes due later, and never once the answer has started to be spoken. Thanks to
  Isaac Finnegan for the idea (#6).
- **Conversations go on after a settings save or a restart.** Saving the plugin's settings
  or restarting Home Assistant started every conversation over, so "put the ingredients on
  the list" after a recipe found no recipe. What a conversation needs to go on (its history,
  the device it last acted on, which conversation each satellite is in, and turns not yet
  written into the diary) is now stored a few seconds after each turn and when the plugin
  unloads, and picked up again after. Only living conversations are kept: one idle for 6
  hours is dropped, and a satellite finds its conversation again within the time set under
  *Remember a satellite's conversation*. The text is stored in Home Assistant's own storage
  folder, like the diary notes.
- **Reminders for arriving or leaving.** "Remind me to pack my bag when I get home" or
  "Erinnere mich daran, Milch zu kaufen, wenn ich die Arbeit verlasse" now set a reminder
  that comes when that person's location in Home Assistant changes to arriving at or leaving
  the place: home, or any zone by its name. It goes to their phone, and arriving home is
  also said on the satellite where it was set. It comes once, survives restarts, shows in
  "what reminders do I have" and the Memory tab, and lapses unused after 30 days. A place
  that is not a zone, or a person whose location is unknown, gets a clear "not set".
- **New to-do lists by voice.** "Make a hardware store list with screws and glue" creates a
  new list (a Local To-do list, as if added under Settings), shows it to Assist so it can be
  filled, read and ticked off by voice from then on, and puts the items on it. A list that
  already has that name is used instead of making a second one, but only if it is exposed
  to Assist; a list kept from Assist is never written to. Lists are never deleted by
  voice. It can be switched off under Configure -> Tools (*New lists*).
- **The voice prompt can be re-sent while nobody talks**, for model servers that forget it
  after a while or when another app uses the same model, so the next voice question would
  wait for the whole prompt again. The Advanced option *Re-send the voice prompt
  periodically* (off by default) sends it again every 10 minutes (*Re-send every
  (seconds)*, 60 to 900), as one request with a one-word reply that any voice turn stops.
  Only servers the read-in setting covers get it. On Ollama it also keeps the model loaded,
  and the interval is shortened to end a minute before *Ollama keep-alive* would unload the
  model (5 minutes when empty); with a keep-alive under two minutes nothing is sent. Ported
  from Isaac Finnegan's #7.

### Changed

- **Shorter setting descriptions.** Every description in the setup and options dialogs
  (and the sidebar page, which shows the same text) is now one or two sentences; the longest
  were over 600 characters.

### Fixed

- **The diary no longer keeps the weather, news or what's on this weekend.** Such notes were
  recalled weeks later as if still true. The note writer now leaves out the weather and anything
  true for only a few days (news, current events, today's or this weekend's events, traffic,
  the state of the home), and a note about the weather is dropped in code whatever the model
  writes. A note that holds only until a known date (an event, an offer, a plan) carries that
  date: from the day after, it is no longer recalled and the daily clean-up removes it.

- **"How much longer is the printer going?" reads the printer, not the timers.** The model
  takes such a question for a timer and asks the timer tool with the device as the name. When
  no timer has that name, the tool now looks for an exposed sensor of that device holding a
  remaining time or an end time (matched on its name, aliases or device name; "printer" also
  finds "printing") and answers with it, instead of "no timers are running".

- **A spoken request starting with "Calculate" or "Explain" is no longer dropped as
  talk in the room.** Requests that start with calculate, explain, convert, translate,
  compare and similar words (German berechne, erklär, übersetze, ...) count as said to the
  assistant. And a turn dropped as talk that is said again on the same satellite within two
  minutes is kept: talk in the room does not repeat itself.

- **Home Assistant's Assist-only MCP address no longer doubles its tools.** Home Assistant
  also serves its MCP tools at `/api/mcp/assist`. Set up as an MCP server, that address ran
  next to the built-in Home Assistant tools, so the model saw every tool twice. It now counts
  as Home Assistant's own server, like `/api/mcp`; another API's address (`/api/mcp/<api
  id>`) stays a server of its own. Spotted in Gremkos' fork.
- **"Move the music here" no longer answers "nothing is playing" while music plays.** The
  model answered from its own conversation, without looking, when the music had been
  started from another satellite. A plain request to move the music ("Move the music here",
  "Move the music to the bathroom", "Verschieb die Musik hierher", "Can the music follow me in
  here?", and the same in the other languages) is now carried out without the model: the
  plugin finds what is playing in any room and moves it. On a satellite the music moving is
  the answer; typed, it says where it went, and "nothing is playing", "already playing
  there" and "no speaker there" are said plainly. Other wordings still go to the model,
  which is now told to always check, and a move with no room named goes to the satellite's
  own room.
- **Several items put on a list at once count as added when any of them went on.** The
  result of each tool call now records whether it worked, instead of every check reading it
  from the text; for a list write of several items the joined text began with the first
  item's result, so one failed first item made the whole write look failed.
- **"I've created the list" is checked too.** A reply saying a list was created, or that
  things were put on a list ("I've put them on the list", "Ich habe die Liste angelegt"),
  while no list was written now counts as a false claim like "I've added". All 7 languages.
- **A false "done" no longer costs the whole answer.** When a reply claimed something that
  did not happen (a light switched, a message sent, a fact saved, a reminder set), the whole
  reply was replaced with the error line, so an explanation, a joke or a recipe asked for in
  the same breath was lost, and a satellite spoke half of it before the error. Now only the
  sentence with the false claim goes and the error line follows the rest. A reply that was
  nothing but the claim (or "Okay." and the claim) still gets the error line alone.
- **"Give me a recipe and put the ingredients on the list" keeps the recipe.** The model
  answered with the recipe and "I've added the ingredients" but added nothing, and the
  check for false claims then replaced the whole answer, recipe included, with "I couldn't
  carry that out". A request to put things on a list that wrote nothing now gets one more
  try at the list write; if that fails too, the recipe stays and the reply says plainly
  that nothing was added. When the retry does add them, the reply names the list they
  really went to, instead of the first answer's guess (which said "the shopping list" for
  the cookie baking list). Items the model sends as a list ("1 cup butter, softened") are
  no longer split at their commas, and the new-list tool now reports success the way the
  other tools do, so a true "I've added them" after it is never taken for a false claim.
- **Long list requests are no longer dropped as talk in the room.** "Adds the required
  ingredients for the Christmas Butter Cookie recipe to the cookie baking list" (speech-to-text
  heard "Add" as "Adds") was ignored as overheard talk: the filter did not know "adds" or
  "create" as the start of a request, and knew only the shopping list by name. Requests now
  also count when they start with create, adds, puts, sets, turns or plays (German: erstell,
  leg), or mention any list (German: any word ending in -liste).
- **Old notes no longer answer questions about the weather.** The notes from earlier
  conversations told the model to answer from a note whenever one answered the question,
  so "Wie wird das Wetter am Wochenende?" got a past weekend's forecast from a diary note,
  without looking at the weather. Notes now count only for what was said then: weather,
  the time, the state of the home, prices and news are always looked up. Asking again about
  a recommendation, a recipe or an explanation still answers from the note.
- **No more "I'll remind you" when nothing was set.** Asked for a reminder it could not
  set ("when I arrive home", before the change above), the model answered as if it had,
  and the diary even kept it as a note, but nothing ever came. A reply that says a reminder
  or alarm was set, or that the assistant will remind, while no reminder or alarm was made
  is now replaced with "I couldn't set that, so there is no reminder." (all 7 languages).
- **The AI Task entity has a name again.** It belonged to no device, and since it takes its
  name from its device, Home Assistant listed it with no name at all. It now sits on the
  agent's device next to the conversation agent and sensors. Spotted in Gremkos' fork.
- **A request from a phone is no longer taken for talk in the room.** The filter for speech
  heard after a false wake also ran on the Companion app, which has no wake word, and dropped
  "Message Sam. I'll be there in 40 minutes." without a reply. It now runs on satellites only,
  and messages are recognised as said to the assistant on satellites too: a turn that starts
  with message, text, write, email, ask, inform, notify or ping, or that says "let Sam know"
  or "message" (German: schreib, schick, sende, frag, gib, lass, informiere, benachrichtige,
  or "Nachricht" or "Bescheid" anywhere).
- **Diary notes of an unrecognised voice no longer guess a name.** A conversation in which
  voice ID did not recognise every turn belongs to nobody, and its notes are shown to
  everyone. The note writer still named a person in them ("Anna was informed about today's
  news"), copying the earlier notes it reads. It is now told not to, and a note that still
  starts with the name of someone in the home says "the person" instead.
- **Timers on Home Assistant 2026.12.** 2026.12 replaced the timer manager's methods with
  coroutines, so cancelling, pausing, resuming and changing the time of a timer by voice
  failed in announce mode. It also keeps a timer that a satellite with a timer list starts
  (announce mode off, the default) in that list, where the timer tools did not look: "how
  long is left?" answered that no timer was running. Both places are read now, on old and
  new versions alike.
- **A timer set on a phone rang nowhere.** In announce mode Home Assistant accepts a timer
  from the Companion app, which has no speaker for the announcement, so it ran out in
  silence; with announce mode off it was refused. A phone's timer now always goes the
  announce-mode way and arrives on that phone as a notification, and is also announced on
  the speaker chosen under the new Advanced option *Speaker for timers set on a phone* (a
  satellite or a media player).

## v1.5.0

### Heads-up when updating

- **Short talk after a false wake now gets no answer.** A short spoken turn that shows no
  sign of being meant for the assistant, names nothing in your home and gives the model
  nothing to do is dropped silently (see Fixed). If a real request ever goes unanswered,
  look for "ignored overheard talk" in the Home Assistant log.
- **The voice prompt is read in ahead on local servers of every kind**, not only Ollama:
  after a restart or a tool change, one request with a one-word reply while nobody talks.
  Services on the internet are left out. To switch it off, set *Read the voice prompt in
  ahead* to *Never* under Configure → Advanced.
- **With *Calendar entries* on (the default), the assistant reads calendars with its own
  tool** and Home Assistant's calendar tool is left out. Switch *Calendar entries* off under
  Configure → Tools to go back to Home Assistant's.

### Added

- **Reading the calendar by whole days.** *"What's on tomorrow?"*, *"Do I have anything
  on Friday?"* and *"What's on this week?"* now read every calendar exposed to Assist
  for exactly the days asked (one day by default, up to 31), with each event under its
  own date and with its time, its calendar when there are several, and "already over"
  for today's past events. Home Assistant's own calendar tool reads one calendar at a
  time, from now to the end of today or for a week, and a model asked about tomorrow
  could read today's events out as tomorrow's (reported by Isaac Finnegan). While
  *Calendar entries* is on under Configure → Tools, Home Assistant's calendar tool is
  left out; switched off, it is used as before. A weekday the user named wins over a
  date the model miscounted, as when adding an event.
- **The voice prompt is read in ahead on more servers.** After a restart or a change to the
  tools, the plugin already had Ollama read the voice prompt in while nobody was talking.
  llama.cpp, LM Studio, vLLM and MLX servers on your own network now get the same, which
  matters most on a Mac, where reading a 10k-token prompt takes long. New setting *Read
  the voice prompt in ahead* (Advanced): the default covers Ollama (not its cloud) and
  servers on your network (home addresses, `.local` and other home names, Tailscale);
  *Always* adds services on the internet, where it costs money; *Never* turns it off.
  A server that does not answer is asked again later, waiting longer each time (up to 15
  minutes); one that refuses the request for good is not asked again until the agent is
  set up again. A typed chat turn stops a read-in in progress; a voice turn lets it finish,
  since it needs the same prompt read. Idea and first version by Isaac Finnegan.
- **Optional cache metrics (off by default)**, contributed by Isaac Finnegan. With *Log prompt-cache token counts* on
  (Advanced settings), successfully decoded OpenAI-compatible chat responses (vLLM,
  llama.cpp and the like) produce an INFO line with reported prompt, cached and completion token
  counts, or `n/a` when unavailable. Native Ollama requests, failed HTTP requests and
  invalid JSON are not instrumented. A decoded response can be logged even if its message
  format is subsequently rejected. The metrics line includes no prompt, reply, tool,
  model, URL, key or conversation ID; no extra request is sent.

  Home Assistant's default WARNING logging hides INFO lines. To see them, configure the
  provider logger in `configuration.yaml` (merge this into any existing `logger` block):

  ```yaml
  logger:
    default: warning
    logs:
      custom_components.ai_plugin.providers.openai_compat: info
  ```

  This enables other INFO messages from that provider too; it does not change the
  contents of those other log messages.

### Changed

- **Each delivered reminder is logged** (INFO): which satellite spoke it and whose phones
  got the push. A reminder set from the phone app has no satellite and only reaches the
  phone, and "it never came" could not be told from "it went somewhere unheard".
- **Satellites no longer read out the temperature scale.** Some TTS engines spelled it
  letter by letter ("78°F" came out as "seventy-eight degrees eff"), reported by Isaac
  Finnegan. On a voice satellite every reply, streamed or not, now says "78°" instead of
  "78°F" and "22°" instead of "22°C", and "78 degrees F" loses the letter too. The
  engine reads the degree sign in its own language. Typed Assist keeps the scale, and so
  does the saved conversation.

### Fixed

- **Talk in the room after a false wake is no longer answered.** The wake word fires on
  the TV or on people talking, and the assistant answered whatever speech-to-text made of
  it; when the answer ended on a question the microphone reopened and caught more (three
  turns of a conversation in the room answered in a row). A spoken turn is now dropped
  like an echo (no reply, no follow-up, nothing kept) when it reads like talk rather than
  a request:
  - **Ten words or more** (six in two sentences or more) with no question mark, no
    clause that starts like a question or an instruction, nothing the assistant looks
    after, and no command the shortcuts know. On a week of real voice turns it caught 4
    of the 5 overheard ones and none of the 64 others.
  - **Shorter turns** (*"Little white flowers on it."*) cannot be told from a short request
    by their words alone ("Kitchen." got the very same "I didn't understand what you'd like
    me to do" in replay). Such a turn is only a suspect when, besides the above, it greets
    or thanks nobody, names no room, floor or device of the home, and comes more than two
    minutes after the last turn on that satellite. A suspect gets no early speech, and it
    is dropped only when the model calls no tool for it, before any retry could push the
    model into acting on it. Replayed on gemma-4-12B with a real home's names: 14 of 14
    made-up snippets in seven languages dropped (4 of 4 runs each), and none of 36 real
    voice turns.
  - The words behind both checks are in the language files for all seven languages, and
    every language's words count on every pipeline, so a German request on an English
    pipeline is kept. A short overheard question ("Is it the old guy?") reads like a real
    one and is still answered. Typed turns are never dropped. Each drop logs "ignored
    overheard talk after a false wake".
- **"Except" with a bent lamp name, or without "all".** *"Switch off all lights except for
  beds left"* switched nothing: the plural matched no lamp, and the model sent it as a room.
  A name after "except" that matches no lamp whole is now matched by shared words, so
  "beds left" finds the lamp with the alias "bed left" (only when no room is named).
  *"Turn off the lights except for a bed left"* (no "all") was refused by the whole-home
  guard; with an except clause and no "all", the sweep now covers the room named before
  "except", or else the room the satellite is in.
- **An Ollama that was asleep or still starting was used the wrong way until a reload.**
  The plugin asks the server once whether it is Ollama. When nothing answered, it decided
  "not Ollama" for good and used Ollama's OpenAI endpoint, which ignores the context
  size: the prompt was cut to Ollama's small default, so tools went missing without an
  error. Only a clear answer now counts; otherwise it asks again after 30 seconds.
  Found by Isaac Finnegan.
- **Home Assistant 2026.12 renamed its calendar and to-do reading tools**
  (`calendar__get_events`, `todo__get_items`). Under the new names they were taken for
  tools the user had added, which turned off the checks for a reply that claims an
  action no tool did. Both names are now known.

## v1.4.1

### Heads-up when updating

- **Every Home Assistant user now gets the AI Plugin page in the sidebar**, not only
  administrators. Others see a reduced page: the model link, the counters and the live
  feed, and only their own saved facts, scheduled items and diary notes. Settings, the
  server address, error texts, *Check now*, *Reload plugin* and other people's entries
  stay with administrators, and the server refuses those commands to everyone else. To
  hide the page from everyone, switch off *Show AI Plugin in the sidebar* under
  Configure → Advanced.
- **The live feed is kept across restarts.** The last 20 turns are stored in
  `.storage/ai_plugin_activity.<entry>`. The counters still start again at zero.

### Added

- **"What did you just say?" after an announcement.** An automation that speaks
  ("Laundry is done." through `tts.speak`, `assist_satellite.announce`, a `tts` media link
  or a Music Assistant announcement) sounds like the assistant but never passed through
  it, so the model answered that it had said nothing. Now the last announcement is quoted
  with its time, as long as it came after the assistant's last reply on that satellite
  and within the last 10 minutes. Seven languages.
- **Answering "which one?" with just the name.** When a command named a device nothing
  matched ("Turn off backlight." for "bed right") and the next short answer names one
  ("Bed right."), the answer finishes the first command within 60 seconds instead of
  being a message of its own. Yes, no, okay, a new command or "never mind" are left
  alone.
- **Control center for every user**, with their own entries editable (see Heads-up). An
  entry is someone's own when it is filed under their login or the person linked to it.
- **Delete a single entry from the live feed** with the × on it.
- **Voice recognition on shared logins.** A spoken turn from a login that no person is
  linked to, such as a wall tablet signed in as "Tablet", is now recognised by voice like
  a satellite turn. Typed messages there, and every turn on a person's own login, are
  unchanged. An unrecognised voice on such a login can no longer save facts, as on a
  satellite.

### Fixed

- **"Turn off bed right" switched off every light in the bedroom.** When a room command
  also names lamps ("the bed lights", "that left one"), brightness and on/off now change
  only the lamps whose names or aliases the words point to. "The lights in the bedroom"
  still means all of them. A lamp name that matches nothing exactly ("left" for
  *Bed Left*) is found by its words when exactly one lamp in the room has every one of
  them; otherwise the model decides, as before.
- **An area alias such as "bed room" swallowed the word "bed"** in "the bed lights", so
  the whole room was switched. Room names are now taken out of a sentence only as whole
  phrases.
- **"Switch on all lights except the entrance light" switched the entrance light on**
  when another area had "entrance" as an alias. A device named after "except" is now
  left out of the sweep, wherever it is.

## v1.4.0 — the control center

### Heads-up when updating

- **New: the AI Plugin control center in the sidebar** (administrators only). See below.
  If you do not want it, switch off *Show AI Plugin in the sidebar* under Configure →
  Advanced.
- **Six new diagnostic entities** appear on the AI Plugin device. None of them is exposed
  to Assist.
- **Keep *Prefer handling commands locally* off** in your voice assistant. The README now
  says why: with it on, follow-ups such as "set it to 60%" lose their target, those turns
  are missing from the control center, and the plugin's timers are bypassed.

### Added

- **Control center: the AI Plugin page in the sidebar.** One place to see what the
  assistant is doing and to change how it works:
  - **Model link**: whether the model server answers and how fast, with a *Check now*
    button, *Reload plugin*, and, on Ollama, how much of the model sits on the GPU, its
    context and when it unloads. Small charts show the last health checks and reply times.
  - **Live feed** of the last 50 turns, with the satellite, the reply time, the tools each
    turn used and any safeguard that stepped in. Turns answered by an automation's
    sentence trigger are shown too. Counters since the last start.
  - **Every setting on tabs** instead of form steps: model server with a model picker,
    model tuning, dialog, voice recognition with enrollment per person, built-in features,
    web search and an in-place MCP server editor.
  - **Memory you can edit**: add, change or delete saved facts per person, edit or delete
    diary notes, and cancel alarms, reminders and scheduled actions.
  - API keys, search keys, MCP tokens and environment values never reach the page: it
    shows only whether one is stored. Turns are kept in memory only.
  - New option *Show AI Plugin in the sidebar* (Advanced, on by default). The options form
    keeps every setting.
- **Diagnostic entities** for dashboards and automations: *Last reply time* (seconds, with
  the satellite and tools), *Turns* and *Safeguard triggers* (counts per kind, kept across
  restarts), *Next alarm* (a timestamp), *Model server* (connectivity, with response time)
  and *Model loaded* (Ollama only: whether the model is in memory).
- **Travel time home.** When a Waze, Google Maps or HERE travel time sensor starts at a
  person (or one of their trackers) and is exposed, "How's the traffic on the way home?"
  and "When will Anna be home?" are answered from it, not from a web search.
- **Written confirmations in text chat and the app.** "Turn off the printer" typed in
  Assist or the Companion app now answers "Printer is off." Satellites stay silent after
  an action, as before.

### Fixed

- **"Set it to 60%" changed the wrong lights** after a lamp was switched on by its alias.
  Brightness and thermostat commands now match aliases too, and the next "it" knows which
  lamp was meant.
- **"Play BBC World Service Radio" found no station.** A station name with "radio" or
  "station" in it is searched again without that word, and a station whose stream is dead
  is skipped for the next one with the same name (up to three).
- **A question about the world was answered from an old diary note.** "Any celebrations
  in Berlin today?" repeated events a note from an earlier week mentioned, without a web
  search. A note now stands in for a search only when the question is about you.

## v1.3.0 — radio stations, speaker groups, and Assist when the model is down

### Heads-up when updating

- **New option: *Use Home Assistant Assist when the model server is down*** (Advanced, on
  by default). See below.

### Added

- **Radio stations by name.** "Play RTL radio", "Play Radio Eins" or "Play WDR 2" plays
  the station through Music Assistant's radio search instead of a song of that name. "Play
  radio" with no station asks which one, and a short answer to "Which station?" is taken
  as the station's name.
- **Music on a speaker or speaker group by name.** "Play jazz on all speakers" plays on a
  Music Assistant group or speaker called that (name or alias), even when it belongs to no
  room. A name that speech recognition got slightly wrong is matched by sound.
- **Home Assistant Assist takes over when the model server is down.** If the model server
  cannot be reached or does not answer in time, and nothing has happened yet in that turn,
  the turn goes to Home Assistant's built-in Assist agent, so lights, timers and other
  built-in commands still work by voice. For a minute after that, turns go straight to
  Assist instead of waiting for the server again.
- **"I'm leaving" gets a short goodbye** in all seven languages and ends the
  conversation, instead of "I've noted that you're leaving".
- **Automations with a conversation trigger now fire** through this agent. Before, Home
  Assistant ran sentence triggers only for its own agent. A matching sentence answers with
  the automation's response.
- **A misheard message recipient is read as the name it sounds like.** Speech
  recognition has no list of the home's names, so "Message *aren't* that I'm late" or the
  answer to "Who should I tell?" is matched against the people with a phone (English and
  German).

### Fixed

- **"Where am I?" answered with the home's address** while you were out. It now uses
  your person entity, like "Where is Anna?".
- **A question about an earlier conversation triggered a web search,** and a stranger's
  page was read out as if it were yours. Such questions ("What were your thoughts about
  …", "Did I tell you …") now stay with the diary and saved facts, and the diary finds
  the note by its topic.
- **A calendar event, alarm or reminder landed on the wrong weekday** when the model
  miscounted the date. When you name exactly one weekday, it goes on that weekday.
- **"What time is…" followed by a longer question was answered with the clock.**
- **Turns answered from the calendar, alarms, devices or saved facts are left out of the
  diary,** where a note would go stale when those change.
- **A reply could be spoken twice:** a streamed sentence claiming something was saved or
  done was still played after a check had replaced it.
- **Faces such as "(⌐‿⌓c)" were read out in pieces.**
- **Tools from integrations that start late were missing** from the first turns after a
  Home Assistant restart.

## v1.2.0 — remembers earlier conversations, Home Assistant's tools built in

### Heads-up when updating

- **Home Assistant's own tools are built in.** Devices, sensors, exposed scripts, to-do
  lists and calendar reads work without the *Model Context Protocol Server* integration
  and without a long-lived token. A configured MCP server pointing at this Home Assistant
  is skipped (the MCP list marks it as not used) and can be removed. If that integration
  is set up, its choice of APIs and its read-only switch are still used.
- **The diary is on by default.** Notes are private per person unless *Share
  conversations between people* is turned on. The search model (about 40 MB) is downloaded
  once from this repository; until it is there, notes are found by their words.
- **New menu step Memory.** *Long-term memory* moved there from Advanced, together with
  how long a satellite keeps its conversation (default 15 minutes, as before).

### Added

- **A diary of earlier conversations.** Ten minutes after a conversation goes quiet, the
  model writes a few short notes about it. A follow-up on another device or days later,
  such as "About the stir-fry you suggested, how do I start?", is answered from them, in
  any of the plugin's languages. Device commands and small talk are left out. "Forget our
  conversations" deletes the speaker's own notes; notes are deleted after 30 days.
- **Configure → Tools: built-in features can be switched off** one by one: timers, alarms
  and reminders, calendar entries, messages, announcements, moving music and finding a
  phone. Use it when your home already does one of them another way, for example with a
  script exposed to Assist. The plugin's tools and prompt rules for it go, and your own
  tool gets the call.
- **Calendar events can be removed by voice.** "Delete the dentist on Friday" removes it.
  If the name was misheard or matches more than one event, the assistant lists them and
  asks; "the one at 10" then picks by time.
- **Doors and windows.** "Are all doors and windows closed?" reads the door and window
  sensors and says when a room has none, instead of answering "yes".
- **"Except" for rooms.** "Close all blinds except the bedroom" leaves the bedroom alone.

### Fixed

- **A fan command with no room named switched every fan in the home.** "Set the air
  purifier to 30%" now changes the one in the satellite's room, unless "all" or
  "everywhere" was said. The same holds for on, off, toggle and blind positions.
- **After a fan speed or a blind position was changed, the model was asked again**
  as if nothing had happened.
- **"Close the blinds" missed covers of another kind.** Blinds, shutters, shades and
  curtains now count as one, and awnings, garage doors and gates are left out of a
  room-wide command.
- **"Delete the test appointment" also matched "Test 2",** because "appointment" counted
  as part of the name.

### Known issues

- **A diary note can leave out a detail of an answer,** such as a figure, and the model
  may then say it never mentioned it.
- **A conversation not yet written to the diary is lost when Home Assistant restarts**
  within ten minutes of it.
- **Once, a question about the calendar created an event.** It happened on the first turn
  after a restart and did not happen again in five repeats; the cause is not known yet.

## v1.1.2 — broadcasts, messages and fewer repeated facts

### Heads-up when updating

- **After "What should I announce?" or "What should I say to Anna?", the next thing said
  on that device within 60 seconds goes out word for word.** "Never mind" cancels it, and
  "not to Anna" goes back to the model. Anything else said in that minute is sent too.
- **"Also play in the bathroom" now gets a fixed reply while music is playing, and nothing
  moves.** Rooms can't be grouped reliably: a Nest Mini can't run Sendspin, and it drops
  out of a group a few seconds after the join reports success.
- **Messages and reminders to an Android phone now go out at high priority,** so a phone
  that is idle doesn't hold them back. iPhones are unchanged.

### Known issues

- **A correction may not find the earlier reminder when the speaker isn't recognised,**
  because it was stored under a person. The old reminder then stays.
- **A satellite can answer its own reply when a separate speaker starts late.** The
  microphone now waits for the speaker Mic to MediaPlayer routes the reply to. Other
  setups with a separate speaker can still hear it.
- **Names can be misheard by speech-to-text,** and a misheard message is sent as heard.
  The reply repeats a message it was given as an answer, so this can be noticed.

### Fixed

- **Saved facts were repeated in the conversation on every turn.** With 96 facts the
  prompt grew by about 2,300 tokens per turn, and now by about 90. The facts go in again
  only when the model can't already see them: after a change, another speaker, or a
  summary that replaced them. Your first turn is the same size as before.
- **A broadcast interrupted the satellite that asked, and its reply was lost.** It also
  played on each satellite's own speaker, not the one Mic to MediaPlayer routes replies
  to. It now speaks in every other room, through the routed speaker, and confirms aloud.
- **"Broadcast." followed by the message wasn't announced.** The assistant could say it had
  announced something when it hadn't. Any wording that makes the model ask what to announce
  now works too.
- **The microphone could reopen while a reply was still playing,** so the end of the
  reply became part of the answer. "What should I announce?" followed by "Hello" went out
  as "Should I? Hello."
- **In the Companion app and the Assist panel the model didn't know who was speaking,** so
  "send a message to the other person" asked who that was, or picked the speaker. It now
  gets the name of the person signed in, unless a voice was recognised.
- **"What should I say to Anna?" could end without a message being sent.** An answer that
  sounded like a request, such as "I'm getting hungry", was taken for one.
- **The assistant could say a message had gone out when it hadn't.** That reply is now
  replaced by "I couldn't send that." in the speaker's language.
- **The assistant could claim other actions it hadn't done,** such as "I've moved the music"
  or "I've removed eggs". That reply is now replaced by the action-failed message.
- **"Move the music here" could pick the wrong room.** "Here" now means the room of the
  satellite that heard it, and a playing group's queue moves as a whole.
- **Several items said in a row became one shopping list entry.** "I need oat milk,
  parmesan" now adds two. "Mac and cheese" and "1,5 l Milch" stay whole.
- **Stray characters at the end of replies.** Leftovers of emoticons such as `٩ﮩ` got past
  the filter, were spoken, and were copied by the next reply. Text in other scripts stays.

### Changed

- **Setup text says "the assistant"** where it used a name for it.

## v1.1.1 — works on Home Assistant 2026.11

### Heads-up when updating

- **Correcting a reminder or alarm now replaces it.** "Actually, make it 4" removes the
  earlier one if it has the same text, kind, repeat setting and person or room. Saying
  "also" or "another" keeps both.

### Known issues

- **A correction may not find the earlier reminder when the speaker isn't recognised,**
  because it was stored under a person. The old reminder then stays.
- **A satellite can answer its own reply.** Unchanged from v1.1.0: when the reply plays
  on a separate speaker that starts late, the microphone can reopen first and hear it.

### Fixed

- **The plugin did not load on Home Assistant 2026.11.** That version moved to `mcp` 2,
  and setup failed with `cannot import name 'streamablehttp_client'`. The plugin now
  works with `mcp` 1 and 2, so older Home Assistant versions keep working. HTTP, SSE and
  stdio servers are all handled, and a failed tool call still reads as failed.
- **The assistant could say it had changed a reminder when it hadn't.** A reply claiming an alarm
  or reminder was changed, when none was, is now replaced by "I haven't changed anything.
  Tell me the new time and I'll set it." in the speaker's language.
- **A corrected reminder could fire at both times.** The model often set the new time
  without cancelling the old one, then said it had updated it.
- **Stray characters reached the speaker.** Leftovers of emoticons, such as `٩ⅴ` or `⸜⸜`,
  are removed from replies. Ordinary punctuation and text in other scripts stay.

### Changed

- **CI runs the tests against both `mcp` 1 and `mcp` 2.** The test requirements pinned
  `mcp` below 2, which is why the failure above was not caught in advance.

## v1.1.0 — stays in the room, and says what it did

### Heads-up when updating

- **Telling the assistant something no longer saves it.** Only an explicit request does, such
  as "remember" or "merk dir". A plain "I like tea" stays in the conversation only.
- **A lights command that names nothing stays in the satellite's room,** and so does
  anything that says "in here" or "hier". "All the lights" and a named room still work.
- **Switching a satellite's pipeline language starts a new conversation,** so what was
  said before the switch is gone from its memory.
- **Eleven Home Assistant tools are no longer offered,** because a plugin tool covers
  them (listed under Changed). A call that still arrives runs as before.

### Known issue

- **A satellite can answer its own reply.** When the reply plays on a separate speaker
  that starts late, the microphone can reopen first and hear it. Seen once, with
  *Ignore the satellite hearing its own reply* off. That option should catch it, but
  it has not been tried against this case.

### Fixed

- **A misheard word could switch an unrelated device.** "Turn the back on." matched the
  a lamp named "Backup Lamp". The on/off shortcut now matches a device name on whole words only,
  and anything else goes to the model.
- **A plain "Turn off the lights." could spread to other rooms.** Some models ask for the
  whole home; refused, or even after succeeding, they then switched lamps one by one.
  A lights command naming nothing else now stays in the satellite's room, as "in here"
  does. "All the lights" and a named room still work.
- **"In here" could reach other rooms.** The model could send another room, or a lamp
  in another room. A command that says "in here" or "hier" now stays in the satellite's
  room, unless it names a different room or excludes this one.
- **"Every lamp a different colour" ended with one colour, in silence.** The model sent
  several colours to the whole room, each replacing the last. A second room-wide colour
  in one turn is no longer run, and the model is told to go lamp by lamp.
- **"A show on Netflix" counted as a command.** "on" as a preposition triggered the
  command retry and offered device tools on a question about TV.
- **Clearing a setting in the options form did nothing.** The form leaves a cleared
  field out and the old value stayed saved. Temperature, top_p and the other fields with
  no default now really clear.
- **A refused "forget" could say a stored fact was not stored.** When the request did
  not name the fact, the plugin told the model to say so. It now says nothing was
  removed and asks which fact is meant.
- **"Enough for today." forced a web search.** A time word alone no longer forces one;
  the message has to ask for something. "Enough for today" also ends the conversation.
- **"Wake me." could set an alarm for a time nobody said.** Asking for an alarm and
  naming no time now gets asked what time.
- **"What day is today?" forced a web search.** The word "today" made a question the
  clock already answers take 7 to 26 seconds. The day, date or time asked on its own no
  longer searches.
- **With reasoning on, a command could fail before its tool call.** The first reply to
  a command is capped at 128 tokens, and reasoning counts against that. The cap no
  longer applies while reasoning is on.
- **"Enable model reasoning" broke every turn on a model that cannot reason.** Ollama
  refuses such a request with HTTP 400, and the error was spoken as the reply. Settings
  now refuse the option for such a model. If it gets there anyway, through a model
  chosen later or an option saved earlier, replies work as usual without reasoning and
  a notification says the option has no effect.
- **"Forget" could say a stored fact was not there.** With a voice it did not
  recognise, the plugin refuses to change memory, but the refusal only said nothing was
  saved. The model then answered "I couldn't find that in my memory" with the fact
  listed. It now says the voice was not recognised and to try again.
- **A pipeline language switch kept the old conversation.** A satellite keeps its
  conversation for 15 minutes, so after German turns an English pipeline went on
  answering in German, and a German answer then reached English speech-to-text. A
  change of pipeline language now starts a new conversation.
- **"I've noted that" with nothing saved.** Stating a fact could get a spoken
  confirmation with no save behind it. A reply that claims a save nothing backs is now
  replaced by a sentence saying it was not saved and how to ask for it. With long-term
  memory off it only says it was not saved. A reply after a tool ran is left alone,
  including a memory tool you brought yourself.
- **A web search could be read and still answered from memory.** One result naming
  an out-of-date office holder was enough for the model to prefer the name it already
  knew, though two others named the current one. Search results now tell it to believe them
  over its memory and to go with what most of them say. This reduces the mistake but
  does not remove it.
- **Asking about the weather twice could give another place's weather.** The second
  time the model answers from its earlier reading, and a word like "today" then forced
  a web search with no location that replaced the answer and took 7 to 11 seconds.
  Weather with no place named no longer forces a search.
- **The first words of an answer to a follow-up question could be lost.** The
  microphone stayed shut for about 2.5 seconds after the question ended, so "one
  minute" arrived as "1.". The wait after the reply stops playing is now 0.3 seconds
  instead of 1, and the room is checked twice as often.
- **"Forget that I like X" could hang for 30 seconds and then fail.** With thinking
  off the model copies the style of the examples it reads. Examples written as
  `index=4` made it write that inside a tool call, where the server's grammar then
  kept emitting digits until the request timed out (8 of 8 on one such request, none
  of 6 after). Every example the model reads now uses `index: 4`, which also ended a
  500 error on "Turn off the lights in 2 hours".
- **"Cancel all my timers" could cancel nothing and still say it had.** Home
  Assistant's own cancel-all skips any timer that carries a conversation command,
  and announce mode puts one on every timer. `cancel_timer` now ends them all when
  the request says all, and a room named in the request limits it to that room.
- **"Set a timer for one minute." could take four tool calls.** The model sometimes
  writes a number as `minutes=1` inside a tool call, and all of it arrived as one
  argument name, so the timer was refused until the model wrote it differently.
  Those arguments are now taken apart before the tool runs.
- **"Play jazz" could hang for 30 seconds after the music had started.** Asking for
  an empty reply after a music tool made the model repeat its thought marker until
  the request timed out (9 of 20 on a captured request; a long German conversation 6
  of 6). Nothing asks for an empty reply any more. Silence after music was already
  done in code.
- **An alarm set just after midnight could ring a day late.** The model sometimes adds
  `day: tomorrow` to "wake me up at 7". Before 05:00 "tomorrow" now means the next
  time that clock comes, which is also what it means when said at that hour.
- **"Wake me up at 7 every weekday" no longer takes several refused calls** when the
  model gives the repeat again as the day.
- **"Unmute the bedroom"** works when the model passes the room as the device name.
- **A device name copied with its room ("TV @ Living Room")** reaches the tool as "TV".
- **With long-term memory off, a German "merk dir" was falsely confirmed.** It now
  says it cannot save, in the user's language.
- **An alarm clock symbol and the arms of a face such as `٩(◕‿◕)۶`** are now removed
  from replies before they are spoken.
- **The guard against music waking a satellite no longer depends on the self-echo
  filter.** With *Ignore the satellite hearing its own reply* off, it never ran.
  It now needs only voice recognition.

### Changed

- **Facts are stored only when you ask.** A fact is saved only on an explicit request
  such as "remember" or "merk dir", in any of the shipped languages. The code enforces
  this, not only the prompt.
- **Smaller tool list.** Eleven Home Assistant tools that a plugin tool already
  covers are no longer offered: pause, resume, next, previous, volume, relative
  volume, mute, unmute, `HassLightSet`, `HassCancelAllTimers` and `GetDateTime`.
  `exposed_only` stays only on `list_entities` and `get_entity`. On the install
  this was measured on, the full request went from 12,632 to 11,248 tokens of a
  16,384 context, leaving about 37% more room for history and the reply, and an
  uncached read from 8.8 s to 8.0 s. Cached turns are as fast as before.
- **Shorter voice prompt.** Rules that repeat a tool's description are gone: the full
  request went from 11,254 to 10,725 tokens and an uncached read from 8.0 s to 7.6 s.
  The alarm, reminder and message examples stay, because replays showed they steer
  the model, for instance a message to one room going to every room without them.
- **"Set an alarm for 10 minutes for the pasta"** now sets a named timer, and says so.
  "Alarm in 10 minutes for the pasta" still sets an alarm.
- **Setting the volume or muting is now silent, like other media commands.** The
  change is the confirmation, and a spoken reply on a speaker playing music
  interrupts it.
- **"Set the volume to 40" with nothing playing** now means the speakers in the
  satellite's room.
- **`media_command` takes a device name**, so "mute the TV" still reaches the TV
  now that Home Assistant's own volume tools are gone. A name that matches no
  player is said back rather than applied to whatever is playing.

## v1.0.0 — alarms, reminders and music that makes room

### Heads-up when updating

- **Find my phone is now always on.** The switch is gone and a saved "off" is
  ignored. Anyone within reach of a satellite can ring a household member's
  phone at full volume, even on silent. It reaches only phones that run the
  Companion app and belong to a person.
- **Music in the room goes down to 20% while a satellite listens.** There is
  no switch for this.
- **The prompt grew by about 2,200 tokens** for the new tools and rules: the
  system prompt and tools went from about 10,600 to about 12,900 of 16,384 on
  my setup, which leaves about 3,500 for history and the reply. Below a context
  window of 16384 there is little room left for them.

### Added

- **Alarms, reminders and things to do later.** *"Wake me up at 7"*, *"Remind
  me to take out the trash tomorrow at 6"*, *"Turn off the lights in 30
  minutes"*. They are stored, so a restart does not lose them. Before, the
  last of these started a timer and said it would turn the lights off, while
  they stayed on.
  - An alarm speaks every 10 seconds for up to 3 minutes, until *"stop"* or
    *"snooze"*. It says "Your alarm is ringing." unless the request said what
    it is for ("Time to wake up", "The pasta is ready").
  - A reminder is spoken once and sent to the person's phone. *"Remind Anna to
    buy milk at 5"* goes to Anna's phone, or is spoken here if she has none.
  - A later command runs as if just said, in the same room. It is never
    carried out straight away.
  - After downtime, alarms and commands still run if less than 10 minutes
    late and reminders if less than 24 hours late. The rest are dropped and
    logged, so a light never switches off hours later.
  - Replayed against the voice model: 19 scheduling requests in English and
    German called the right tool with the right arguments in every run.
- **Calendar entries by voice.** *"Put the dentist on my calendar for Friday at
  10"* writes to a calendar that is exposed to Assist and accepts new events. A
  birthday repeats every year on its own, *"every week"* and *"every month"*
  work too, and a one-off date gone by is refused instead of being added where
  nobody would see it again.
- **Messages.** *"Tell Anna dinner is ready"* is a notification on Anna's phone,
  with your name if the assistant knows who you are. *"Tell the kitchen…"* is
  spoken on the satellite in that room.
- **Moving music.** *"Move the music to the bedroom"* uses Music Assistant's
  queue transfer. *"Wake me up at 7 with music"* schedules the music, as an
  alarm only speaks.
- **Music goes down while a satellite listens**, because a satellite cannot
  cancel a speaker that is not its own, so the music reads as someone still
  talking. A short command kept the microphone open for 4.7 to 7.1 s with music
  playing, and 1.2 to 2.1 s with this. It follows the satellite's state
  in Home Assistant, so it should work without Mic to MediaPlayer too, though
  it has only been used with it so far. A TV and group players are left alone.
- **"Play some music" plays from your saved taste.** *"Remember that I like
  jazz and soul"* once, then a random genre from it, a different playlist each
  time, shuffled. With nothing saved it asks what you would like to hear.
- **A conversation lasts 15 minutes on a satellite.** *"And the bedroom?"* still
  knows what it follows after a few minutes of quiet. The Assist panel still
  starts over when reopened.
- **A switch for the long-term memory**, under Advanced, for setups with their
  own memory, for example through an MCP server. Off removes `remember`,
  `recall`, `forget`, the `[USER FACTS]` block and the memory rules from the
  prompt, and a tool of the same name from an MCP server then gets the call.
  Saved facts stay on disk. On by default, and when on the prompts do not change
  by a byte. Off has been replayed, not used on a satellite.
- **`set_climate_mode`.** Home Assistant 2026.7's MCP offers no way to change a
  thermostat's mode. *"Put the heating back to auto"* was answered as done while
  the model sent a temperature of 0 or turned the heating on, and in replay 4 of
  8 such turns switched it off. With the tool, 24 of 24 were right.

### Changed

- *"Turn it down"* moves the volume by 10 points, from the real volume even while
  the music is lowered. It used to move 3.
- *"When I say good night, turn off the lights"* is refused by a fixed sentence
  until routines by phrase exist. The model used to answer that it had scheduled
  it, and nothing ever ran.

### Fixed

- **A repeated command was not carried out.** After a silent confirmation the
  assistant's turn was stored empty, so a second *"Dim the light."* got a
  confirmation or a stall and only the retry acted. Replaying four in a row, the
  first reply acted on 0 of 24 repeats before and 24 of 24 now, with turns of 1.8
  to 2.6 s instead of 2.7 to 9.8 s.
- **A long silence on an action command.** The first reply could loop in hidden
  reasoning up to the token limit: 18.9 s in one case. It is capped at 128 tokens,
  so such a stall ends after 5 to 6 s and the retry acts.
- **Music started in another room.** *"Continue playing."* with no room named sent
  play to every idle speaker in the home. A media command now means the room it
  was said in, and reaches further only if nothing there qualifies.
- **Music woke the satellite and got an answer.** With voice recognition on, a turn
  is ignored if it has at least 6 seconds of audio at no more than 0.3 words per
  second, is not a command or an answer, music is playing in the room, and the voice
  matches nobody. Against 98 logged voice turns this fires on the one known false
  wake and nothing else. Lyrics that come out as a full sentence still get an
  answer, and the music still dips while the microphone is open. The option
  *Ignore the satellite hearing its own reply* turns this off too.
- **A thermostat change got no spoken confirmation**, although it can be neither seen
  nor heard.
- **Timers were announced in the wrong language**: in the default voice of the first
  speech engine rather than the satellite's Assist voice.
- **Web search on past dates.** A query that already names a day or year no longer
  gets today's date added, and a Tavily query naming one day uses the deeper search
  (2 credits instead of 1). Together they found one past match in 9 of 9 phrasings,
  not 1 of 9.
  Brave gets digit dates spelled out (*"May 17, 2025"*), which took a replayed
  conversation from 2 of 4 wrong answers to 4 of 4 right, and its snippets lose their
  HTML tags and entities.
- **On/off-only lights were reported as dimmed.** They are now left out of brightness
  changes and the reply says so.
- **Slow follow-ups after status questions.** *"Are any timers running?"* and *"What
  alarms are on?"* no longer get a retry after their own tool answered. That retry
  made the model read its whole prompt again, 6 to 8 s. *"Set a timer"* no longer
  gets the action retry either.

## v0.10.1 — light colours

### Fixed

- **"Make the light warm white" changed the brightness and left the colour.**
  The light tool that defaults to the satellite's own room had no colour, so
  the request turned into a brightness change, and because that change
  succeeded the spoken reply was dropped: the light stayed the old colour
  and nothing was said. Home Assistant's own `HassLightSet` refused the same
  request, because its colour names have no white shades.
  - `set_brightness` now takes a `color`: a colour name (*red*, *light
    blue*) or a white shade (*warm white*, *neutral white*, *cool white*,
    *daylight*, also *warmweiß*, *kaltweiß*, *blanc chaud*). White shades
    become a colour temperature within each bulb's range. Without a level,
    only the colour changes and the brightness stays.
  - A bulb that can only do white is never given a colour (Home Assistant
    would turn red into its warmest white); the reply says so instead.
  - An unknown colour name is refused rather than passed on, because
    `light.turn_on` silently turns an unknown name white.
  - `HassLightSet` calls with a white shade are converted to its
    `temperature` slot.

Measured on `gemma-4-12B-it IQ4_XS` against the real voice prompt: 50 of 50
colour requests correct (0 of 20 before), 30 of 30 brightness and on/off
requests unchanged.

## v0.10.0 — it knows who is speaking

### Added

- **Voice recognition (speaker ID), off by default.** The assistant can tell
  who is speaking on a voice turn, so each person gets their own memory from
  any satellite. It runs inside Home Assistant on NumPy: no add-on, no cloud,
  no onnxruntime. Switching it on downloads NVIDIA TitaNet-small once
  (~13 MB, Apache-2.0, from this repository's `voice_model/` folder, checked
  against pinned SHA-256 digests) and switches this integration's Assist
  pipelines to a speech-to-text pass-through, which hands the audio to your
  engine unchanged and keeps a copy in memory for 30 s. Turning it off
  switches them back.
  - **Enrollment** by voice (*"Learn my voice, I am Anna"*) or from
    *Configure → Voice recognition → Enroll a voice*: the satellite asks
    eight short questions in its pipeline's language and voice, also when
    Mic to MediaPlayer plays its replies on another speaker. A missed answer
    gets the question again; *"stop"* ends early.
  - **Matching** compares against samples from the same kind of microphone
    first. A person is named only above *Minimum match score* (default
    `0.35`) and with a *Minimum lead* (`0.10`) over the next person;
    anything else is unknown.
  - The fingerprint is computed while the user is still speaking, so a
    turn does not wait for it.
  - Only fingerprints are stored, never audio. It is not a security
    feature and never authorises actions.
- **Find my phone, off by default.** *"Where is my phone?"*, *"Ring my
  phone"*, *"Where is Anna's phone?"* ring the phone through the Companion
  app, in all seven languages. Android speaks on the alarm channel at full
  volume, also on silent; an iPhone gets a critical alert. Three rings, six
  seconds apart. *"My phone"* is the recognised speaker's or the app user's;
  with an unknown speaker and several phones, the assistant asks whose.
  Phones are found through person → device tracker → Companion app, so
  nothing has to be exposed. If Home Assistant last placed the phone away
  from home, the reply says where.
- **Where people are.** *"Where's my wife?"*, *"Is Anna home?"* and *"Who is
  home?"* are answered from the exposed person entities, with *"my wife"*
  resolved through the speaker's saved facts. Before, the model said it had
  no information without looking. An away person's answer carries their
  last street address only when the Companion app's *Geocoded location*
  sensor on their phone is exposed too.
- **"One second."** On a voice turn, a web search or another MCP look-up
  still running after 2 s makes the satellite say a short wait line, in its
  pipeline's language and voice. The answer waits until the line has
  played.
- **API keys for stdio MCP servers.** The add and edit screens have an API
  key field and the environment variable it goes in.

### Changed

- **Memory is per person on satellites.** With voice recognition on, a
  recognised speaker reads and writes their own facts. When it recognises
  no one, `remember` and `forget` refuse and say nothing was saved, instead
  of saving into a store that belongs to nobody. An unrecognised speaker is
  told the voice could not be recognised this time, never that it is not
  registered.
- **Saved preferences apply to every answer.** A saved "always use metric
  units" now reaches a question about anything, not only questions about the
  user (feet in 12 of 12 replays before, metric in 20 of 20 after).
- **Wikipedia is no longer offered as a popular MCP server.** Wikimedia
  rate-limits the User-Agent every copy of the server shares, and its
  look-ups then outlast the tool call. Web search answers the same
  questions. Existing setups keep it until removed.

### Fixed

- **The conversation summary never reached the model.** It was stored as an
  assistant message at the front of history, which every request drops, so
  summarization only cut history to the last 8 messages. It is now an
  `[EARLIER CONVERSATION]` block, and the recent turns kept verbatim are
  bounded by tokens instead of a fixed count. This also affects v0.9.56.
- **Follow-ups re-read the whole conversation.** The per-turn context block
  (`[CURRENT TIME]`, `[SPEAKER]`, `[USER FACTS]`, `[LAST ACTION]`) is now kept
  in history, so each request extends the previous one and Ollama reads only
  the new turn (1.6 s → 0.5 s of read-in after one web search, growing with
  every turn).
- **The voice prompt is read in ahead of turns** after a restart, a late MCP
  connect or a text turn, instead of costing 7–8 s on the next voice turn.
  Only when voice actually reaches this agent.
- **The same web search ran up to four times in one turn.** A repeated
  look-up with the same arguments now returns a note to answer with what was
  already found (12 of 12 replays answered).
- **To-do lists exposed after start were out of reach**, and Home Assistant
  2026's namespaced tool names (`todo__HassListAddItem`) matched none of the
  plugin's checks. MCP tool lists are fetched again when exposure changes or
  entities are added or removed. Namespaces are hidden from the model unless
  two tools would clash, and duplicate MCP tools are sent once.
- **A follow-up said into a quiet room was dropped as echo** when the reply
  had ended within the last 6 s, even though the plugin had reopened the
  microphone itself after the room went quiet.
- **Forced web searches.** The online-question check searched the raw
  question whenever it held a time word, including advice questions and
  answers already grounded in the house. It now fires only when the model
  used no tool at all, and questions about the user's own plans no longer
  count as web questions.
- "What's today on the news?" was taken for a device-state question and
  forced a second, slower pass.
- Flexing-arm and letter kaomoji such as `ᕦ(ò_ó)ᕤ` are stripped from voice
  replies.
- The self-echo filter's description now says what it drops: fragments of
  one to three words heard while the reply was still playing, never a
  command or a yes/no.

### Notes

- Pairs with **Mic to MediaPlayer v1.5.4**, which now signals the end of a
  reply when the speaker stops instead of seconds later, so the follow-up
  microphone opens sooner on routed speakers.

## v0.9.56 — the lights stay in your room

### Changed

- **License: MIT → PolyForm Noncommercial 1.0.0.** Free for any noncommercial
  use (home, hobby, study, research, charities, schools, public bodies);
  commercial use needs a separate license. Earlier releases are no longer
  distributed; v0.9.56 is the first release under these terms.
- **HACS installs from a release zip** (`ai_plugin.zip`, `zip_release` in
  `hacs.json`), so the HACS downloads counter now counts installs and updates.

### Fixed

- **`set_brightness` no longer sweeps the whole home on a guess.** "It's a bit
  dark in here" came back as `set_brightness(area='all')` and turned on every
  light in the flat. `set_area_state` already refused a wildcard the user never
  said; `set_brightness` only guarded an *omitted* area. A wildcard without an
  explicit "all" in the message is now treated as omitted: a satellite falls
  back to its own room, a text chat is refused.
- **"Too bright" and "too dark" now pick the brightness direction.** When the
  model sends `set_brightness` without a command, the plugin recovers it from
  the utterance, but only knew comparatives ("darker", "heller"). "It's too
  bright here" took four tool rounds before the model guessed an absolute
  level. *too bright* / *zu hell* now mean dimmer, *too dark* / *zu dunkel*
  brighter.

### Docs

- **Recommended model: `hf.co/unsloth/gemma-4-12B-it-GGUF:IQ4_XS`.** In long
  voice conversations `UD-Q3_K_XL` could slip into hidden thinking that never
  ended. It used all of Max Tokens, returned no text and no tool call, and the
  user heard the fallback after ~15 s. On replayed real requests the 3-bit
  quant came back empty in 9 of 33 runs, `IQ4_XS` in none, at the same
  generation speed. Details in the README's benchmark notes.

## v0.9.55 — the model decides when to keep listening

**'Listen for follow-up' has a third mode: *Let the AI decide*.** The option
was a switch: on, the satellite reopened its microphone after every reply;
off, never. It is now a choice of *Always* (the default, and what every
existing install keeps), *Let the AI decide* and *Never*.

In *Let the AI decide* the microphone reopens only when the reply ends with a
question — "Which room do you mean?" keeps listening, "The kitchen light is
on." ends the turn. That is the signal Home Assistant's own LLM agents use
(`ChatLog.continue_conversation`), and it was chosen over the alternatives on
cost:

- **A `keep_listening` tool** would make the decision explicit, but on a local
  12B model a meta-tool means one more pass through the tool loop on every
  voice turn, and one more place to fail to close it.
- **A hidden marker in the reply** would reach the speaker whenever the model
  leaked or mangled it, because replies stream to TTS sentence by sentence.

The question mark costs nothing: no extra tokens, no round trip, and it
works with streaming. What it needs is a model that only asks when it means
to, so this mode adds one rule to the voice prompt — end with a question
only to get a missing detail, a choice or a confirmation, never with filler
like "Anything else?". Without it a small model tacks a question onto every
reply and the mode collapses into *Always*. The rule is added only in this
mode, so the prompt and Ollama's prefix cache are byte-identical for
everyone else.

Every guard that ended a conversation still does, in every mode: close
phrases, the self-echo filter, the chained-turn cap and the force-end device
list. An empty reply (media actions confirm by playing) ends the turn.

**Upgrading changes nothing.** The setting is stored under the same key; the
old `true` reads as *Always* and `false` as *Never*.

**The README was rewritten** for people deciding whether to install: a short
pitch and grouped highlights first, HACS and setup buttons, the model
recommendation as a table with the benchmark detail folded away, and the
feature guides, configuration reference and troubleshooting below. Two
statements were corrected on the way: the language count (seven since
v0.9.53, not six) and the self-echo threshold (70 % of word pairs in order,
not 80 % token overlap).

## v0.9.54 — four files stop being four files

No behaviour change in this release: same tools, same patterns, same
replies, same 512 tests passing before and after. What changed is that
the four largest files, 7106 lines between them, stopped holding
unrelated things together.

- **`shortcuts.py`** (1231) → a package with one module per family:
  sensor readings, clock and sun, media transport, single-device on/off,
  whole-area sweeps, and the echo-filter classifier. They shared a
  registry walk and nothing else; that walk is now `registry.py`, and
  the `async_should_expose` dance it wrapped — which existed in four
  copies, two logging the failure and two silently passing — is one
  function failing open, as all four did.
- **`orchestrator.py`** (2192) → the turn logic in `core.py`, and the
  judgements it calls on beside it: `grounding` (did the model act, or
  only promise to?), `online` (does this need the web?), `toolcalls`,
  `textproc`, `delta_gate`, `location`. The system-prompt blocks, timer
  completions and last-action resolution move to mixins.
- **`config_flow.py`** (1286) → `config_steps`, `options`, `mcp_steps`
  (396 lines of add/edit/remove screens) and the shared `schemas`.
- **`tools/ha_local.py`** (2397) → one module per tool family. Timers do
  not touch lights and media does not touch discovery; they shared a
  registry object and a response cap, which is now what `core.py` and
  `formatting.py` hold.

Largest remaining file is `orchestrator/core.py` at 954 lines, of which
`async_process` is 555. Cutting that method apart changes control flow
rather than moving it, so it waits for a change that can be argued on
its own evidence.

**`docs/superpowers/` is removed** — 5534 lines of April and May planning
documents. The four plans carried 169 unchecked boxes and no checked
ones: they were task lists for an agent workflow this repo uses nowhere
else, and the work shipped without them being ticked. One plan and spec
pair specified `PROMPT_HINTS_I18N` / `CONF_TRIGGER_LANGUAGES`, replaced
two days later by the YAML i18n layer and since deleted — the only file
naming them now is the test that covers migrating off them. The eval
plan described a throwaway harness in `/tmp`, superseded by
`tests/eval/`. Git history keeps all of it.

## v0.9.53 — Dutch, and the keys nobody read

**Dutch (`nl`) is the seventh language.** Shortcut keywords, spoken replies and
error strings now cover en, de, fr, es, pt, pl and nl. Two Dutch-specific
choices are worth stating, because they will look like mistakes otherwise:

- **Sensor readouts carry no article.** Dutch splits these labels over de-words
  (*de temperatuur*) and het-words (*het vermogen*), so any fixed article in
  `attr_state` would be wrong for about half of them. `"{label} is {val}{unit}."`
  is correct for both genders and is how a value is read out loud anyway.
- **The nine sensor labels are capitalized, the three sweep labels are not.**
  Every template that uses a sensor label puts it first in the sentence; the
  sweep labels sit mid-sentence ("alle lampen zijn uit").

Device patterns cover both Dutch word orders — "doe de keukenlamp aan", "zet het
licht aan", "sfeerlamp aan" — with separable verbs (aan/uit/af/open/dicht) and
the bare `activeer` / `deactiveer` forms, each asserted by a test.

**Three i18n keys are gone, in every language.** `templates.fallback_no_sensor`,
`keywords.area_prefixes` and `patterns.sun_full` were specified in the 2026-05-05
multilang design, shipped, and then read by no code path at all — six
translations maintained for values that could never be spoken. A new test
asserts each language's key set *equals* English's, in both directions; the
loader only ever warned about keys a language was missing, which is how these
survived.

Also in this release:

- **Lint runs in CI.** A `ruff check` job on pyflakes plus the E9 syntax rules,
  narrow on purpose: undefined names, dead imports and unused locals, not style.
  It found two real ones — `re` was used in `i18n/__init__.py` annotations
  without being imported, and `BaseExceptionGroup` needed the target version
  pinned — plus thirteen dead imports, all fixed here.
- **The root `icon.png` is removed.** v0.9.52 moved the integration icon to
  `brand/`; this 438 KB copy at the repository root was referenced by nothing.
- **`docs/superpowers/` has a README** stating what those documents are: a
  design archive, accurate when written, not maintained.

Known gap, unchanged: `translations/` still holds English only, so the config
and options dialogs are English in every install. The README no longer implies
otherwise.

## v0.9.52 — the integration shows its icon

Home Assistant showed a blank placeholder for AI Plugin. The icon sat at `custom_components/ai_plugin/icon.png`, a path Home Assistant never reads. Since 2026.3 a custom integration supplies its icon from a `brand/` folder, so the icon now ships as `brand/icon.png` (256 px) and `brand/icon@2x.png` (512 px), redrawn at full resolution. The unused `icon.png` is removed.

HACS 2.0.5 still loads thumbnails from the brands CDN, which no longer accepts custom integrations, so the HACS store card stays blank until HACS itself switches to Home Assistant's local brand images.

## v0.9.51 — "how much is left on the timer?" finds the timer

Recorded on this install with timer announcements on: "Set a timer for 20 minutes" at 16:13:50, "How much is left of the timer?" at 16:14:46 answered that there were no timers, and the timer announced itself at 16:33:57. The model was reporting what it was told.

Announce mode starts every timer with a `conversation_command`, so Home Assistant calls the plugin back at expiry. HA's timer intents treat such timers as delayed commands and skip them when looking a timer up (`_find_timer` / `_find_timers` in `intent/timers.py`), so `HassTimerStatus` returned an empty list and cancel, pause, resume, add and remove time could not find the timer either.

`timer_status`, `cancel_timer`, `pause_timer`, `unpause_timer`, `increase_timer` and `decrease_timer` now work on HA's timer manager directly, by timer id. Only `start_timer` still goes through the intent. The status reply states the time left on each timer, its set duration and whether it is paused, and it works from the chat sidebar too, not only from a satellite. When a request could mean several timers, the calling satellite's own timer is preferred; if that still leaves more than one, nothing is changed and the model is asked to check with you. Delayed commands from other integrations stay excluded, as in HA.

Also in this release:

- **"Resume the timer." no longer reaches the media shortcut.** The shortcut runs before the model and matches "resume"; with any exposed speaker idle it would have sent `media_play` to it and returned an empty reply instead of resuming the timer. It now leaves any sentence that mentions a timer (timer, Wecker, Countdown, Stoppuhr, Eieruhr, including compounds such as "Nudeltimer") to the model.
- **Timer names match without the word "timer".** "Nudel-Timer", "nudel timer" and "Nudel" name the same timer.

Known gap: in voice mode the model does not yet pass a name for German compounds — "Stell einen Nudel-Timer auf 9 Minuten" starts an unnamed timer, so two unnamed timers can only be told apart by asking.

## v0.9.50 — the follow-up stops waiting for an estimate once it has heard the answer end

v0.9.49 measured 4.0–4.6 s from answer end to reopen with a 2 s quiet gap, where 1 s settle + 2 s gap should give about 3 s. The remainder was the spoken-length estimate (2.5 words/s + 1 s, counted from generation): it still acted as a minimum wait even when the reply's playback had been seen start and stop, and real TTS finishes sooner than that estimate.

The estimate is now used only when no playback of the reply is ever observed. When playback is seen, the microphone reopens after it ends, the 1-second settle and the configured quiet gap — nothing else.

## v0.9.49 — the pause before a follow-up is yours to set

With "Quiet gap before listening again" at 2 s, the microphone reopened 8.1–8.2 s after an answer finished. Six of those seconds were not the setting: the delayed follow-up reused the echo filter's 6-second grace — the window in which a turn arriving after playback is still treated as possible echo — as its own wait for quiet.

The follow-up now waits for its reply to finish playing, then a fixed **1-second settle**, then the configured quiet gap. Measured with a 2 s gap: **4.0–4.6 s** after the answer ended (6.6 s after a long answer), down from 8.1–8.2 s. The rest is the spoken-length estimate (2.5 words/s + 1 s from generation), which still sets a minimum wait and runs slightly longer than real TTS. Set the gap lower (minimum 0.5 s while the plugin reopens the microphone) for a quicker follow-up, higher if the satellite still hears the end of its own reply. The echo filter keeps its 6-second grace for classifying turns, so a real echo that slips in is still caught.

The satellite's own media player now also counts while waiting for quiet, so a satellite that speaks its own reply reopens after that playback ends rather than on the spoken-length estimate.

## v0.9.48 — the follow-up opened the microphone into its own answer

"Ignore the satellite hearing its own reply" was on, and the assistant still answered itself. Recorded on this install:

```
21:16:03.1  reply generated: "Today is Saturday, September 12, 2026."
21:16:06.5  quiet check: room speaker idle for 189 s -> room counted as quiet, wait the 2 s gap
21:16:08.3  TTS starts on the Cast speaker (5.2 s after the reply)
21:16:08.8  microphone reopened, half a second into the answer
21:16:13.0  STT: "Today is Saturday, September 12th, 2026." -> run as a command
```

Two independent misses, both fixed:

**The quiet check ran before the answer had started.** The delayed follow-up estimated the reply's speaking time from generation and then asked "is a speaker in the room playing?". TTS mirrored to another speaker can begin seconds later, so that check saw an idle room and the microphone opened into the reply. The follow-up now **waits for the reply to start playing first** (up to 8 s), then for the room to go quiet, then the configured gap. The caller's own player counts as a start too, so a satellite that speaks its own reply keeps the old timing; if no playback of the reply is ever seen, it falls back to the spoken-length estimate after 8 s.

**STT rewrote a number, and the text filter fell just short.** The echo match compares word pairs, and "12" vs "12th" breaks both pairs that touch it — 3 of 5 on that reply, under the 0.7 threshold. Ordinal spellings are now reduced to the bare number on both sides before comparing ("12th", "1er", "12e", "12º" → "12"/"1"), so that echo scores 5 of 5. Commands that merely share a number ("set the lights to 40 percent") are unaffected.

## v0.9.47 — "brighter" was a number the model had to guess

Asked to make the living room brighter, the model set every lamp to 100%. Asked to dim them, it turned them all off — four lights off in the same second, 2026-09-07 18:46:02Z.

Neither was a model failure. **There was no relative-brightness capability to call.** `set_area_state` is `turn_on / turn_off / toggle` only, so a room-scoped brightness request had no tool that fit; brightness was reachable only through HA's `HassLightSet`, which is absolute, and where `brightness: 0` turns the light off. So "dim" → 0 → off is a straight path, not a misfire. The system prompt said nothing about *brighter* or *dimmer* either. The model was asked to convert a relative word into an absolute percentage without knowing the current one, and 100 and 0 are the obvious guesses.

**New — `set_brightness`**, shaped like the `media_command` volume controls that already handle exactly this for audio (`'lauter'` → `volume_up`):

```
"brighter" / "heller"      -> set_brightness('brighter', area='living room')
"dimmer" / "dunkler"       -> set_brightness('dimmer')
"set the lights to 40%"    -> set_brightness('set', level=40)
```

Each step is **20 percentage points**, applied per light from *its own* current level — staggered lamps at 20/50/90/95% step to 40/70/100/100%, not to one shared value. The read-modify-write happens in Python, not in the model.

**`dimmer` floors at 10% and can never reach 0**, so dimming never switches a light off. Turning off stays `HassTurnOff` / `set_area_state`, where it belongs.

`brighter` on a light that is off turns it on at one step. `dimmer` skips lights that are already off and says so.

**Two defects found while building it, both worth knowing about:**

- **A tool in `TOOL_SCHEMAS` but missing from `TOOL_NAMES` is sent to the model, called by it, then routed past `ha_local` into the MCP branch where it fails — and the model quietly falls back to `HassLightSet`.** The symptom is indistinguishable from the bug being fixed. `TOOL_NAMES` is hand-maintained and is *not* derived from `TOOL_SCHEMAS`; both now carry a comment saying so, and `test_set_brightness_registered_in_both_places` pins it.
- **An omitted scope must not widen to the whole home.** `set_area_state` guards this in its dispatcher; the first cut of `set_brightness` did not, so a bare "make it brighter" with no satellite `device_id` — any text-chat call — addressed every light in the flat. It now refuses and asks which room. From a satellite there is always a `device_id`, so it still resolves to the caller's room silently.

Small models drop enum arguments constantly — the same defect the area ladder exists for — so an omitted or unrecognised `command` is recovered from the utterance (DE/EN/FR/ES/PT/PL) rather than refused. Measured before that recovery existed: the model called `set_brightness(area='Wohnzimmer')` with no command at all, the handler rejected it, and it fell straight back to `HassLightSet` and 100%.

## v0.9.45 — the plugin reopens the microphone, not the satellite

Three releases of filters, and the loop kept coming back. The recorded runs show why: every echo is the tail of a reply, and the tails STT mangles beyond recognition ("I don't know what I could roll into that", "so we just want to check") carry nothing left to match. Filtering was always downstream of the real problem — **the microphone opens too early**.

A satellite reopens its mic when its **own** playback ends. With replies routed to separate speakers (Google/Cast via Mic to MediaPlayer — the only way to use speakers whose vendor won't run the Assist pipeline), that is about a second before the room goes quiet, and nothing in the conversation API can move it.

**New — `Quiet gap before listening again (seconds)`** (Advanced options, default 0 = unchanged):

Above 0, AI Plugin takes the re-arm away from the satellite. It ends the turn so the mic stays shut, waits for the speakers in that room to actually stop, waits the configured gap, then reopens the microphone itself with `assist_satellite.start_conversation` — empty message, no preannounce, so it is a silent listen with no chime and nothing spoken. **3 seconds** is a good starting point.

The follow-up arrives as a new Home Assistant conversation, so history is remapped back onto the conversation it continues — "and in the bedroom?" still knows what came before.

Falls back cleanly: satellites that don't advertise `START_CONVERSATION` keep the old behaviour, as does a delay of 0, an empty (TTS-suppressed) reply, or any error reopening the mic. A turn arriving from the device cancels a pending reopen, so the wake word always wins.

The echo filters from v0.9.42–v0.9.44 stay as a net underneath — with a real quiet gap they should have nothing left to catch.

**v0.9.46:** the wait-for-quiet loop measured "is a speaker playing" against the maximum wait rather than the age of our own reply, so a TV already running in the room would have held the microphone shut until the 90-second cap. Only playback that started with our reply holds it now.

## v0.9.44 — the echo net has to live with the room's other speakers

The playback-overlap rule from v0.9.43 asks whether a speaker in the caller's room was playing. In this install the living room also holds a TV and two Chromecast targets, all area-assigned — so "something in the room is playing" was true for entire evenings, and every short follow-up during a film would have been read as echo.

**Fixed:**
- **Only playback that began with our own reply counts.** A player that is still playing now qualifies only if it *started* after we produced the reply (within a second of slack). Our TTS starts a second or two after generation and therefore always passes; a TV that has been running for an hour, or a music queue from before the conversation, never does. The just-stopped branch is unchanged — it is already bounded to six seconds.

*This is the trade-off of routing TTS to room speakers rather than the satellite: the mic re-arms before the room goes quiet, so the filters have to tell our own audio apart from everything else in the room. They now do it by origin, not just by presence.*

## v0.9.43 — the echo HA can see but no matcher can read

v0.9.42 cut the recorded loop from ten turns to two. This closes the case it could not:

```
15:25:21  satellite -> listening        (mic opens; its own player is idle)
15:25:22  wohnzimmer_2/big/small speaker -> idle    <- TTS still playing here
15:25:22  voice detected
          "...like Trumbull County!"  reaches the agent as  "tremble down"
```

The satellite mirrors its TTS to other speakers in the room and re-arms the microphone when its **own** playback ends — about a second before the room actually goes quiet. STT then rewrites that last second into different words entirely, so there is nothing left for a text matcher to compare: "tremble down" shares no letters worth matching with "Trumbull County". The bigram filter, the tail rule and every threshold in between are blind to it by construction.

**Fixed:**
- **Playback-overlap echo detection.** HA's own state records what the text cannot: a `media_player` in the caller's room was playing, or had just stopped, while the microphone was open. A turn is now treated as echo when four things hold at once — it is one to three words, our own reply could still have been playing, a speaker in that room was playing or stopped within six seconds (measured gaps on the recorded echoes: 2.9s, 3.1s, 3.9s), and the words are not something the user could plausibly have said. The dropped turn ends the session, so the chain stops there.
- **Never swallowed:** a recognisable command in any supported language ("turn it off", "next", "lights off", "alle Lichter aus") or a bare answer ("yes", "no", "louder", "again") is kept no matter how the timing looks — those are exactly the short turns a real follow-up consists of. The satellite's own player is excluded too, so the wake-word chime can't trigger the rule, and a fresh wake-word turn is never affected because it requires a recent reply of ours.

*Root cause worth knowing: this class of loop only exists because TTS is mirrored to speakers whose playback the satellite cannot see the end of. Playing replies on the satellite itself — which has echo cancellation — removes it entirely. The filters here are a net under that, not a substitute for it.*

## v0.9.42 — follow-up listening stops talking to itself

**New:**
- **Whole-home sweeps confirm out loud.** "All lights off" now answers "OK, all lights are off." (localised, and it names the domain — lights, fans, sockets). Only whole-home sweeps speak: a room-scoped or caller-room sweep is happening in front of you, so it stays silent as before.

**Fixed — 'Listen for follow-up' feedback loop:**

A recorded loop from this install (ten consecutive runs, 11:17–11:20, of which two turns were human) shows exactly how it sustained itself, and it was not one bug but three.

- **Short tails are now recognised as echo.** The mic re-arms as TTS playback ends, so it catches the reply's last words — "…in your home now!" comes back as "home now". Fragments that short sit below `ECHO_MIN_TOKENS`, where the bigram filter deliberately doesn't look, so they ran as fresh commands. A new tail rule matches a short turn against the reply's *ending*, in order, allowing one STT slip once the fragment is 3+ words; a single word must be the reply's very last word, so "stop" and "louder" still get through. Its window follows playback rather than the clock: the stored timestamp is from when the reply was *generated*, and a 60-word reply is still being spoken 20 seconds later.
- **A detected echo now ends the session.** This is the one that mattered. Echoes were already being dropped — but the reply kept the mic armed, handing the reverb another go, and one fragment we happened not to recognise restarted the loop for real. In the recorded loop, turn 2 was correctly dropped and turns 3–10 followed anyway. Ending the session there stops all eight.
- **Undetectable tails are bounded by a chain breaker.** "…list all areas and entities we have connected!" was heard as "and I choose to be out connected" — two words in common, no shared word pairs, too long for the tail rule. Nothing can match that reliably, so the chain is capped instead: after four turns that each arrive while the previous reply could still be playing, no further follow-up is offered. Measuring against playback (not a fixed gap) is what makes it fire — the chatty replies feeding these loops take 20–30s to speak, so every link looked unhurried by wall clock. The recorded worst case drops from 10+ turns to 5.

Both replays are committed as regression tests, with the recorded timings.

*Trade-off worth knowing: a real follow-up that repeats the end of what was just said, or the fifth turn of a rapid-fire chain, ends the session too. The wake word restarts it.*

## v0.9.41 — "all lights off" actually turns off all the lights

Reported: asking the bedroom satellite to switch all lights on/off did nothing.
Two independent causes, both confirmed against the live install (pipeline debug
runs + core logs from the failed attempts).

**Fixed:**
- **An omitted `area` no longer shrinks a whole-home command to one room.** Small models drop the `area` argument constantly, and `set_area_state` then defaulted straight to the calling satellite's room — so "switch all lights off" spoken in the bedroom turned off the bedroom and left the rest of the flat lit (reproduced live: *"area unspecified, defaulted to caller's area 'bedroom'"*). Scope now follows a precedence ladder: a room named in the utterance wins, then an explicit "all"/"alle"/"whole house", and only then the caller's room. The tool description says so too, since the model was being told to omit `area` for exactly these commands.
- **The plugin no longer confirms actions it didn't take.** With no actuator call in the turn, the model's *"I'll turn off all the lights in your home now!"* was spoken verbatim — the user heard a confirmation while every lamp stayed on (observed three times in a row on qwen3.5:9b before they gave up and used the app). Promise phrasings are now detected in all six languages and replaced with a truthful failure notice (new `err_action_failed` template) once the grounding retry has also failed to act. Genuine post-action confirmations are untouched: the check only runs when nothing actuated.

**New:**
- **Deterministic plural-domain sweep shortcut.** "all lights off", "alle Lichter aus", "éteins toutes les lumières", "turn the fans off" now dispatch straight from the registry, ahead of the LLM — the same treatment media and single-device commands already get, and for the same reason: this is the command class small local models fumble worst. Scope resolution mirrors `set_area_state` (named room → explicit "all" → caller's room); singular nouns ("turn off the light"), named devices, and genuinely ambiguous scopes still fall through to the model. Verified against the live registry: 19 exposed lights flat-wide, 3 in the kitchen, 6 in the bedroom, with unexposed satellite LED rings correctly excluded.

## v0.9.40 — MCP logs that point at the actual problem

**Fixed:**
- **A healthy MCP server no longer logs like a broken one.** Subprocess stderr was logged at WARNING unconditionally, but working servers write there routinely — startup banners, dependency-install chatter, request logs. `wikipedia-mcp` looked broken for weeks purely because it announces itself on stderr, while the servers that genuinely failed (an unpinned `mcp` 2.x dependency breaking their imports) drowned in the same noise. Stderr is now DEBUG when the handshake completed and WARNING only when the connection attempt failed.
- **Failure messages name the server.** Every stdio server was labelled by its bare command, so several `uvx`-launched servers all reported as `'uvx'` and "connection to 'uvx' failed" could not be traced to one of them. Labels now include the args (`uvx --with mcp<2 mcp-server-time`), in both log lines and the "server not connected" tool error.

*Tip for stdio servers whose upstream doesn't cap its `mcp` dependency (`mcp-server-time`, `mcp-server-fetch`, `mcp-server-calculator`): set args to `--with mcp<2 <package>`. The args field is whitespace-split, not shell-parsed — do not quote.*

## v0.9.39 — Review hardening III: the rest of the audit

The remaining findings from the 2026-07-29 adversarial review.

**Fixed:**
- **Self-echo filter is order-aware.** Bag-of-words overlap swallowed real commands that reuse the reply's vocabulary ("turn the living room light on" right after *"The living room light is on."* was dropped as echo). Matching is now on word *bigrams* — an acoustic echo replays the reply's word sequence, a reordered command doesn't. Truncated echo fragments and echoes with an STT error are still caught; repeat-questions now pass through.
- **Omitted area can't silently empty the whole home.** From text Assist/REST (no satellite to infer a room from), `set_area_state` with no area swept every area, bypassing the explicit-"all" guard. It now requires the user to have actually said "all/everything/whole house" — otherwise the model gets the same refusal + specific-device recovery as an explicit `area='all'`.
- **`get_entity` prefers exposed matches.** An unexposed diagnostic entity that happened to match first no longer shadows an exposed entity with the same name fragment; "exists but is not exposed" is only reported when *no* exposed candidate matches.
- **`list_entities` accepts area aliases** like every other area resolver, and an unknown area now returns "Unknown area … Try list_areas." instead of a misleading empty result.
- **`search_entities` marks truncation** ("more exist — narrow the query") instead of presenting a clipped list as exhaustive.
- **Auto-recovery queries no longer mangle device nouns.** Filler stripping used raw substrings, so " an" ate the head of "Anlage" (query became "lage" and found nothing); it is word-bounded now.

**New:**
- **`media_command` volume family**: `volume_up`, `volume_down`, `volume_set` (with `level` 0–100), `mute`, `unmute` — until now volume only worked when the deterministic shortcut regex matched; rephrasings left the model with no valid tool. Prompts updated with the mappings.

**Changed:**
- `hvac_action` replaces the dead `hvac_mode` in the attribute surface (climate entities never expose `hvac_mode`; the current activity lives in `hvac_action`).

## v0.9.38 — Review hardening II: retries, timers, sweeps, shortcut precision

**Fixed:**
- **Grounding retries can no longer re-execute actions.** The state-set, fuzzy-resolve, and web-search verifier retries re-ran the tool loop with the full schema set, so a retry could call `HassMediaNext`/`HassTurnOn` a second time (track skipped twice). Retries now run with a read-only schema subset; the action-command verifier keeps actuators — forcing the action is its purpose.
- **Timer durations no longer absorb numbers from the timer's name.** "Add 5 minutes to the 10 minute timer" summed both numbers into a 15-minute change. The utterance parser now only overrides model slots when the message contains exactly one *contiguous* duration phrase ("1 minute 30 seconds" still works); ambiguity defers to the model's slots.
- **"Turn everything off" / "mach alles aus" work.** The explicit-sweep guard knew "all"/"alle" but not "everything"/"alles" (and now also "sämtliche"), so it refused exactly the phrasings people use most.
- **Sensor/time/sun shortcuts no longer hijack commands and place questions.** "Turn on the heating, it's cold in the living room" was answered with a temperature reading instead of acting; "what time is it in Tokyo" got the local clock; "set an alarm for sunset" got the sunset time. The Q&A shortcuts now skip messages carrying action verbs or >12 words, and the time/sun shortcuts skip "in <place>" questions — all of these fall through to the LLM, which can act or search.

## v0.9.37 — Review hardening: no more silent failures

Five defects from an adversarial review of the reply pipeline, all sharing one root pattern: post-processing keyed on tool *invocation* or regex *presence* instead of *results* or *intent*.

**Fixed:**
- **Failed actions no longer sound like success.** Voice TTS suppression is now result-gated for ALL actuators (it already was for media tools since v0.9.36): a `HassTurnOn`/`set_area_state` call that *failed* keeps the model's spoken explanation instead of being blanked — silence after "turn off the heating" no longer means "maybe". MCP `isError` results are now bracketed like transport errors so downstream success checks can't mistake a failed intent for a performed one.
- **Streaming no longer loses answers.** Once sentences have streamed, the delta stream is what the pipeline speaks — so the gate now delivers a rewritten final reply in full instead of withholding it (repeating a short preamble beats losing the answer), and a safety-close after a partial stream still completes the stream with the authoritative reply instead of stranding the user on "Sure."
- **Narration stripping is sentence-granular and keeps data.** "I'm checking. It's 21 degrees." previously died as one line and became "I couldn't produce an answer"; now only the narration sentence is removed, and any sentence carrying a digit always survives.
- **Media shortcut: questions are never commands.** "What does stop mean?" / "when is the next bus" no longer stop/skip playback with an empty reply; German modal "halt" and conversational "weiter" ("und so weiter") only count as playback commands in ≤3-word utterances; and the shortcut finally respects the conversation exposure list like every other path.
- **German area targeting works with articles.** "pause die musik in der küche" used to swallow the article, miss the area, and silently pause the *whole home*; the suffix regex now matches "in der/dem" before bare "in", with a de-articling fallback in resolution.

## v0.9.36 — "What's playing?" answered; media suppression result-gated

**Fixed:**
- **"What's playing?" got dead silence on voice.** Root cause was a two-part failure: (1) `media_command` had no read-only query, so the model probed the non-existent `command='status'` and got an error; (2) the TTS-suppression pass blanked the reply because a media tool had been *invoked* — even though the call failed and the model had recovered with a correct spoken answer ("Nothing is playing right now."). Suppression is now **result-gated**: only a media call whose result confirms an actual playback change (the `OK` prefix) blanks the reply. Failed calls and read-only queries keep the model's answer audible.

**New:**
- **`media_command('status')`** — read-only now-playing report: title, artist, and player for everything playing (paused listed separately), area-filterable, exposure-respecting, never calls a service. The model was already guessing this command existed; now it does. Prompts (voice + default) route "what is playing / what song is this / was läuft" to it, and a `status` call counts as grounding for the state-set verifier so the turn doesn't pay for a pointless `list_entities` retry loop.

## v0.9.35 — Self-echo filter: follow-up without the loop

**New:**
- **Self-echo filter** (Advanced → *Ignore the satellite hearing its own reply*, on by default). Satellites that play TTS through a separate speaker (Mic to MediaPlayer) re-hear the reply and STT feeds it back as a "user" turn — the self-talking loop when *Listen for follow-up* is on. Acoustic echo cancellation can't help (the satellite's AEC only cancels audio it renders itself, not sound from external speakers), so the plugin does it in software: it remembers what it just said per device and drops any incoming voice turn whose tokens are ≥80% contained in a reply from the last 30 s. The dropped turn runs no command and speaks nothing, so the loop dies — but the session stays open, so a *real* follow-up still lands. Short turns (< 4 tokens: "yes", "stop", "turn it off") are never filtered, and reply memory isn't cleared on a hit so reverb/multi-fragment echoes of the same reply are caught too.
- This makes *Listen for follow-up* usable on TTS-rerouted setups **without** muting the microphone or losing barge-in. (Muting the mic during playback in mic_to_mediaplayer remains a complementary hardware-side option — see the repo discussion.)

## v0.9.34 — Debloat: multi-model routing removed; README rewritten

**Removed:**
- **Multi-model routing** (the v0.9.30 `route_*` options, classification logic, and per-request model override) is gone. It only ever worked across models on a single endpoint, added three settings and a classification layer for a niche win, and switching models per turn costs a model load unless both fit in VRAM — bloat relative to its value. Entries with `route_*` keys in options are silently ignored on next load; no migration needed. One model per config entry again.

**Docs:**
- `_handle_timer_done` now carries a step-by-step explanation of how announce-mode timers work (conversation_command → TimerManager callback → sentinel → mic_to_mediaplayer/assist_satellite announce).
- **README rewritten** to reflect the current integration: streaming, the full shortcut layer, cache-stable prompt architecture ("How it stays fast on local models"), voice timers incl. announce mode, AI Tasks, model introspection, keep-alive option, the feedback-loop device guard, DuckDuckGo default, a complete Advanced-options reference table, and the eval harness.
- Unused imports swept (orchestrator, web_search).

## v0.9.33 — Device-independent timer announcements

**New:**
- **Announce timers instead of on-device ring** (Advanced toggle, default off). The satellite's timer ring plays on its *local* speaker — useless when that speaker is silenced because audio is routed elsewhere (e.g. Mic to MediaPlayer), and unavailable on satellites without timer firmware. With this option, timers started by voice carry a `conversation_command`: HA's own TimerManager calls the agent back at expiry, and the plugin plays a localized announcement ("Timer pasta is up." / "Der Timer pasta ist abgelaufen.", all 6 languages) via `mic_to_mediaplayer.announce`, falling back to `assist_satellite.announce`. No firmware edits, no plugin-side scheduling to drift — cancel/pause/extend keep working on the single HA-managed timer, and timers now work on **any** satellite (the device-support requirement is bypassed).
- Trade-off, by design: the device is never notified about announce-mode timers, so on-device countdown LEDs/ring don't fire.

## v0.9.32 — 'Listen for follow-up' actually works on voice satellites

**Fixed:**
- **Voice satellites honour the follow-up toggle again** (`conversation.py`). The TTS-feedback-loop protection force-ended EVERY voice-satellite turn, which silently disabled *Listen for follow-up after voice replies* on all satellites — including ones with their own speaker and echo suppression (HA Voice PE, standard ESPHome satellites) that handle `continue_conversation` correctly. The blanket force-end is replaced by an explicit guard list: **Advanced → Force-end conversations on these satellites** (device picker). Add only satellites whose TTS plays through a separate speaker (e.g. via Mic to MediaPlayer) — those genuinely re-hear their own reply and re-trigger listening. Close phrases (`thanks`, `das war's`, …) still end any session.

## v0.9.31 — Shortcut coverage: covers and volume

**New:**
- **Cover open/close shortcut** (all 6 languages, `i18n/<code>.yaml` `action_open`/`action_close`). "Open the blinds" / "Mach den Rollladen zu" now resolves deterministically to one exposed `cover.*` entity and dispatches `cover.open_cover`/`close_cover` — same exact→substring→caller-area tiebreak as on/off, ambiguity falls through to the LLM. Cover verbs never actuate non-cover entities ("open spotify" stays with the LLM).
- **Volume in the media shortcut**: volume up/down, mute/unmute, and "set the volume to N percent" (EN+DE) dispatch the matching `media_player` service on whatever is actually playing — no LLM round-trip.

**Deliberately not shortcut**: locks (deterministically unlocking a door on a regex match is a security decision, not a latency optimization) and brightness/color (slot-heavy; the LLM path already benches 9/10 on lights).

## v0.9.30 — Multi-model routing, model introspection, AI Task platform

**New:**
- **Intent-based model routing** (Advanced → three optional model fields; the `route_*` keys reserved since v0.1 are finally wired). Deterministic classification — no LLM classifier: web/research turns → your strongest reasoner, home-control turns (devices, sensors, timers) → a fast decisive model, everything else → the general model. Unset routes fall back to the main model; leave all empty for the previous single-model behaviour. All routes must live on the same endpoint; note that per-turn model switching costs a load unless both fit in VRAM.
- **Model introspection at config time** (Ollama `/api/show`, fail-open). Picking a model that reports no `tools` capability is now a config-flow error instead of a silently broken install; setting a Context Window larger than the model's maximum context length is rejected in Advanced settings.
- **AI Task platform** (`ai_task.py`). The same backend now serves `ai_task.generate_data` for automations and scripts — plain text or structured JSON (schema rendered via voluptuous_openapi, code fences tolerated, invalid JSON raises instead of returning garbage). One more reason the local model is the home's LLM hub, not just its voice.

**Changed:**
- Provider option parsing centralised in `OpenAICompatProvider.from_options` (orchestrator + ai_task share it).

## v0.9.29 — Streaming replies (sentence-safe early TTS)

**New:**
- **Replies stream into HA's chat log** (`conversation.py` `_async_handle_message` + `_attr_supports_streaming`, `orchestrator.py` `_DeltaGate`, provider `async_chat_stream`). Voice pipelines with streaming TTS start speaking after the first sentence instead of waiting for full generation — on a 7-9B model that's seconds of perceived latency per chatty turn. Ollama native backend streams (NDJSON); other backends keep the buffered path.
- Streaming is **sentence-safe by design**, because spoken text can't be recalled: deltas are sentence-buffered with the trailing sentence held back (trailing-filler stripping still works), each sentence passes the same narration/kaomoji/voice sanitation as the final reply, and the gate shuts permanently on any turn where the safety layer might replace or blank the reply — verifier-trigger patterns (state-set, action-command, online-query), actuator calls (TTS suppression), `get_entity` misses, raw tool-call recovery, thinking leaks. Gated turns behave exactly as before.
- The conversation entity now implements HA's modern `_async_handle_message(user_input, chat_log)` contract (chat-session management moves to core; conversation ids come from the chat log).

## v0.9.28 — Deterministic time shortcut, kaomoji-free TTS

**New:**
- **"What time is it" answers deterministically** (`shortcuts.py` `_try_time_shortcut`, all 6 languages via `i18n/<code>.yaml` `time_now`/`time_is`). Live measurements showed 5–8s of LLM round-trip for a clock read; now ~0.01s. Date questions stay with the LLM (localized weekday/month names aren't worth the i18n surface).

**Fixed:**
- **Kaomoji no longer reach TTS** (`orchestrator.py` `_strip_emoji`). `(╯°□°）╯︵ ┻━┻`, `(・_・)`, `ಠ_ಠ` are box-drawing/geometric/CJK/Kannada glyphs outside the emoji ranges, so the stripper passed them to the speech synthesizer. Bracketed groups containing such glyphs are removed whole, leftover glyphs swept after; `21°C` and ordinary parentheses survive.

## v0.9.27 — Latency: cache-stable prompts, keep_alive, background summarization

All four changes target the same number: seconds between speaking and hearing the reply on a local Ollama backend.

**Changed:**
- **Cache-stable prompt layout** (`orchestrator.py`). `[CURRENT TIME]` (minute-resolution) and `[LAST ACTION]` lived at the head of the system prompt, ahead of the tool schemas and history — every minute tick or actuation forced Ollama to re-prefill the entire 3–6k-token prompt. Volatile blocks (`[CURRENT TIME]`, `[USER FACTS]`, `[LAST ACTION]`) now ride in a late system message inserted directly before the newest user turn; the static head (base prompt + custom prompt + location) is byte-stable across turns, so Ollama's prompt prefix cache applies and each turn only pre-fills the new tail.
- **Per-message ha_local schema pruning is now opt-in** (`prune_tool_schemas`, default off). Changing the tool list per message busts the same prefix cache; the few hundred tokens pruning saved are cheaper than the re-prefill. Existing installs change behaviour on upgrade — re-enable in Advanced settings if you prefer pruning.
- **Summarization runs after the reply, in the background** (`orchestrator.py` `_schedule_summarization`). Inline summarization added a full LLM round-trip to whichever unlucky turn crossed the soft context limit; the hard truncation in `get_messages` covers the window until the background pass lands. Same per-conversation lock, so history stays consistent.
- **Shared aiohttp session for web_search and browse_url** (one TCP+TLS handshake, not one per call).

**New:**
- **`keep_alive` option** (Advanced → *Ollama keep-alive*). Sent per request on Ollama's native API (`30m`, `24h`, or `-1` = always loaded; empty = server default of 5m). Replaces the `OLLAMA_KEEP_ALIVE` env-var dance for keeping the model warm between voice turns.

**Not yet:** streaming replies (ChatLog delta streaming → streaming TTS) is the remaining big latency lever; it needs a conversation-entity rework and a live deploy-test cycle, tracked for the next minor.

## v0.9.26 — Context-budget correctness, MCP timeout, localized fallbacks, eval harness

**Fixed:**
- **Tool-schema tokens are now budgeted per request** (`orchestrator.py`, `context_manager.py`). The reserve was computed once at startup from MCP schemas only — before MCP had even connected — so the ~2.5k tokens of built-in ha_local/memory/web/browse schemas were never accounted for. Long conversations overran `num_ctx` and Ollama silently truncated the *front* of the prompt, dropping the system prompt mid-conversation. The orchestrator now measures the schema list actually being sent each turn and passes it to both summarization and history trimming.
- **MCP tool calls have a 15s ceiling** (`tools/mcp_client.py` `_CALL_TIMEOUT`). The integration's `response_timeout` only wraps the LLM HTTP call; a hung MCP tool stalled the whole voice turn indefinitely. Timeouts return an error string the model can relay.
- **Recovery guidance no longer directs the model at missing tools** (`tools/ha_local.py`, `orchestrator.py`). The set_area_state refusal paths told the model to CALL HassTurnOn/HassTurnOff — tools that only exist when HA's built-in MCP server is connected. The orchestrator now passes the actual tool-name set through, and installs without the Hass tools get honest guidance (report the found entity) instead of a dead end.
- **Failure strings are localized** (`i18n/*.yaml` `err_no_answer`, `err_process`, `note_tool_limit`). "I couldn't produce an answer for that." and friends were spoken in English on German/French/… voice pipelines. All six languages shipped.
- **Idle conversation state is evicted after 6h** (`context_manager.py` `evict_idle`, orchestrator lock/last-entity maps). HA mints a fresh conversation id per Assist session; the per-conversation history/lock dicts previously grew for the lifetime of the HA process.
- **CI actually installs the test requirements** (`.github/workflows/test.yml`, `requirements_test.txt`). CI installed an ad-hoc package list missing PyYAML (a hard import of the i18n loader) while `requirements_test.txt` listed `pytest-homeassistant-custom-component`, which the suite doesn't use (tests run against the stubs in `tests/conftest.py`). One file is now the single source of truth.

**Changed:**
- **Default web-search backend is DuckDuckGo** (`const.py`). Brave requires an API key; fresh installs that enabled web search without one got "API key not configured" apologies on every search. Existing entries keep their stored backend. Brave/Tavily remain the recommended quality picks.
- `forget` tool description now states explicitly that BOTH `index` and `fact` must be passed (the handler always enforced it; the schema's phrasing suggested `fact` was optional, sending small models into refusal loops).
- Removed the dead static-context plumbing in `tools/mcp_client.py` (`get_static_contexts` had no caller; it also fetched every server prompt at connect time for nothing).

**New:**
- **Offline eval harness** (`tests/eval/`): drives a live HA install via `POST /api/conversation/process` and scores replies against a per-prompt regex rubric — pass rates, latency medians, real state verification via HA templates for actuation prompts (`--full`), safe read-only subset by default. `home.yaml` (gitignored) carries per-install names. Baseline on the reference install (qwen3-class 8B, voice mode): 26/29 safe prompts, median turn 5.8s; shortcut-served turns ~0.02s.
- README: the "Listen for follow-up" section now documents the actual behaviour — voice-satellite turns always end (TTS feedback-loop protection); follow-up chaining on voice is satellite-side.

## v0.9.25 — Fix on/off shortcut crashing on real registries

**Fixed:**
- `_resolve_named_entity` raised `AttributeError: 'ComputedNameType' object has no attribute 'lower'` on Home Assistant 2026.6, where `entry.name` can be a non-`str` sentinel for auto-computed names. Iterating the entity registry hit such an entry, the whole on/off shortcut threw, and every command fell through to the LLM — so the v0.9.23 deterministic shortcut never actually fired on a live install (unit-test mocks used plain-string aliases and missed it). Candidate names are now filtered to real strings (`isinstance(c, str)`), and the `async_should_expose` check is wrapped fail-open so a single problem entity can't abort resolution. Regression test added.

## v0.9.24 — Bake single-device on/off guidance into the voice prompt

**Changed:**
- `SYSTEM_PROMPT_VOICE` now carries explicit, language-agnostic single-device on/off guidance: "switch/turn X on/off" (and the same in the user's language) is a VERB on a named device → resolve via `search_entities` then `HassTurnOn`/`HassTurnOff`, never `set_area_state`. This is the LLM fallback for cases the deterministic on/off shortcut (v0.9.23) does not catch — ambiguous/unresolved device names, multi-clause commands, and on/off for cover/climate. Behaviour no longer depends on a per-install custom system prompt. Per-language handling continues to live in the i18n shortcut (`i18n/<lang>.yaml`), keeping the prompt itself language-agnostic.

## v0.9.23 — Deterministic on/off shortcut (all languages)

**New:**
- Single named-device on/off now resolves deterministically *before* the LLM, in all 6 i18n languages. Phrasings like "switch the TV on", "TV on", and German "schalte den Fernseher ein" / "mach den Fernseher aus" no longer depend on the small model getting the tool call right.
- New `action_on` / `action_off` regex pattern lists in each `i18n/<code>.yaml` (each captures the device as `(?P<name>...)`). Add or improve a language's coverage by editing its YAML — no Python changes.
- `shortcuts.async_try_action_shortcut`: matches the per-language patterns, resolves the captured name to one exposed entity in switch/light/fan/input_boolean/humidifier/siren (exact then substring match, caller-area tiebreak), and dispatches `homeassistant.turn_on`/`turn_off`. Ambiguous or unresolved devices fall through to the LLM rather than actuating the wrong one. Empty reply (TTS suppression) on success.

## v0.9.0 — Data-driven multilingual support

**Breaking:**
- `trigger_languages` config option removed. Language now follows the HA Assist pipeline (`Assist (DE)`, `Assist (FR)`, etc.).

**New:**
- All per-language data lives in `custom_components/ai_plugin/i18n/<code>.yaml` files. Adding a new language is a YAML PR — no Python changes.
- Schema-validated at load time; bad YAML fails the integration cleanly.
- 6 languages shipped: en, de, fr, es, pt, pl. Contributors can add more via PR — see `i18n/CONTRIBUTING.md`.

**Changed:**
- Per-language hint blocks dropped from the system prompt (~80–160 tokens saved per request).
- Sun shortcut, narration regex, attribute-in-area shortcut now language-symmetric — every supported language uses the same code paths and templates.

## [0.6.5] - 2026-04-28

### Changed

- **`continue_conversation` now defaults to True** (`const.py` `DEFAULT_CONTINUE_CONVERSATION = True`) and the close-phrase check no longer requires the option to be enabled (`conversation.py`). Previously, the AI Plugin only emitted `continue_conversation=True` when the advanced option was toggled on; this caused the satellite-side persistent-conversation flow (SmartMic + mic_to_mediaplayer ≥ v1.4.2) to receive `False` after every reply and end the conversation immediately. With this change, every non-close-phrase reply emits `True`, so the ESP `Persistent Conversation` switch and `end_persistent` routing in mic_to_mediaplayer now behave as intended (stay listening until close phrase). Existing users who explicitly set the option keep their override.

## [0.6.4] - 2026-04-28

### Fixed

- **Conversation close-phrases failed when followed by punctuation** (`conversation.py`). `_match_close_phrase` did a whitespace-bounded substring check (`" {phrase} " in normalized`), so STT outputs like `"Thanks Jarvis."` (trailing period) or `"thanks, Jarvis"` (comma) never matched any entry of `CONVERSATION_CLOSE_PHRASES` and the conversation kept the mic open even when `CONF_CONTINUE_CONVERSATION` was on. The matcher now collapses runs of non-word characters to single spaces (Unicode-aware so German umlauts stay intact) before comparing, so common end-of-utterance punctuation no longer blocks the match. Phrases themselves are normalised the same way so apostrophes (e.g. `that's all`) keep matching.

## [0.6.3] - 2026-04-28

### Added

- **Weather forecast block in `get_entity` for `weather.*` entities** (`tools/ha_local.py`). After reading state + attributes, the tool now calls the `weather.get_forecasts` service (`type=daily`) and appends a `forecast (daily, next 5):` block listing date, condition, hi/lo and precipitation probability. Previously the model only saw current condition + temperature, so questions like "what is the weather going to be today?" or "will it rain tomorrow?" returned only the current state. The forecast comes from the integration HA already polls (DWD, Met.no, AccuWeather, OpenWeatherMap, …); no internet call is added. Entities that do not implement `get_forecasts` silently skip the block. `_get_entity` is now async to make the service call.
- **Prompt guidance updated** (`const.py`). Default and voice system prompts now tell the model to use the forecast block for "today / tomorrow / this week / will it rain / umbrella" style questions, and drop the older "never invent forecasts" wording (no longer needed because the data is now in the tool result).

## [0.5.47] - 2026-04-26

### Fixed

- **Adding any MCP preset that needs a path (SQLite, filesystem) failed with "unknown error"** (`config_flow.py`, `strings.json`, `translations/en.json`). The preset-config form passed `selector.TextSelectorConfig(placeholder=...)`, but `placeholder` is not a valid `TextSelectorConfig` field — HA core whitelists only `multiline / prefix / suffix / type / autocomplete / multiple`. Voluptuous rejected the unknown key on schema build and HA surfaced the generic "unknown error" string with no log line tying it to the config flow. Fix: drop the kwarg, surface the example path through `description_placeholders["example"]` instead, and append `Example: {example}` to the step description so users still see the suggested path.
- **SQLite preset now suggests a non-conflicting path** (`config_flow.py`). Old example `/config/home-assistant_v2.db` is HA's recorder DB and is locked for writes while HA runs — `mcp-server-sqlite` exposes `write_query` and `create_table`, so any LLM-issued write would have collided with the recorder. New example `/config/assistant_notes.db` is auto-created by `mcp-server-sqlite` on first connect (`Path.parent.mkdir(parents=True, exist_ok=True)` + `sqlite3.connect(...)`) and gives the model a private scratchpad to read and write without fighting the recorder. The label was updated to reflect the scratchpad use case.

### Removed

- **XML tool-calling fallback removed entirely** (`orchestrator.py`, `const.py`, `config_flow.py`, `strings.json`, `translations/en.json`, tests). The `xml_fallback` option, the `_xml_tool_loop` method, the `<tools>`/`<tool_call>` system-prompt scaffolding, and the `CONF_XML_FALLBACK` / `DEFAULT_XML_FALLBACK` constants are gone. Every model in the recommended list (Qwen3 8B, Qwen2.5 7B, Mistral 7B, Hermes 3 8B for ≤8 GB VRAM and ministral-3:14b / GPT-4o / Claude / Grok above) supports native OpenAI-compatible function calling, and models that don't are not recommended for this plugin in the first place — the XML path was carrying ~70 lines of orchestrator code, a config option, and four UI strings for a code path that the suggested setups never executed. Existing entries with `xml_fallback: true` in `options` are silently ignored on next load (HA's options store tolerates unknown keys); no migration step is required.

### Docs

- **Mistral 7B added to the bench, Llama 3.1 row removed.** Fresh 51-prompt voice-mode sweep against `mistral:7b` Q4_K_M scored 82.4 % (42/51) at median 0.4 s — fastest of the four tested but the only one that fabricated a German weather forecast for `wie ist das wetter?` instead of calling a tool, and it dumps the system prompt verbatim on bare nouns like `weather` / `events` / `temperature`. Llama 3.1 8B was never benched in this round so it has been pulled from the table; recommendations remain Qwen3 8B for voice, Qwen2.5 7B for text.
- **Ollama-only disclaimer.** Features list now states upfront that only Ollama has been exercised end-to-end. The OpenAI-compatible endpoint should accept OpenAI / xAI / LM Studio / llama.cpp, but those paths are untested.
- **Removed local IP / failure-analysis subsection / stale troubleshooting bullet.** The local address reference, the per-prompt qwen failure-analysis tables, and the obsolete `"Any lights on?" answers about a single light — fixed in v0.5.38` troubleshooting line are all dropped from the README.

## [0.5.46] - 2026-04-26

### Fixed

- **Two follow-up quirks from the v0.5.45 location-bias rollout** (`tools/web_search.py`, `const.py`). Live 25-prompt sweep against Assist showed v0.5.45 killed the Texas hallucination cleanly (0 hits) but exposed two pre-existing pinpoints: (1) injected `near Berlin` returned mostly *Berlin, NY / NJ / MD* hits because DuckDuckGo's region resolver tie-breaks ambiguous toponyms toward the user's IP locale; (2) `weather in Tokyo right now` returned the local Berlin weather entity's numbers because the system prompt's `[WEATHER — STRICT ORDER]` block ran `list_entities(domain='weather')` before the LLM could route the named-place case to `web_search`. Two coordinated changes:
  - **Country disambiguation in injected place.** `_best_place_label` now returns `"<city>, <country>"` (or `"<region>, <country>"`) whenever both fields are populated, falling back to the bare city/region/country/coord chain only when one is missing. Search engines treat the comma-separated form as an unambiguous geo hint, so `near Berlin, Germany` no longer collapses to small-town US results. Idempotent against the existing `_has_place_token` check (the longer label still matches when re-injected).
  - **Named-place precondition in weather block.** Both `SYSTEM_PROMPT_DEFAULT` and `SYSTEM_PROMPT_VOICE` weather blocks now lead with: *"IF the user names a city/country/region different from their home: SKIP `list_entities` and CALL `web_search('weather in <named place>', near_user=false)` instead."* The local weather entity covers the user's home, not Tokyo — telling the LLM to short-circuit on explicit pins routes the query to the same web path that already handles non-home weather correctly.

## [0.5.45] - 2026-04-26

### Fixed

- **`web_search` no longer hallucinates the user's location** (`tools/web_search.py`, `tools/_locality_tokens.py`, `tools/_geocode.py`, `orchestrator.py`, `const.py`, `config_flow.py`, `strings.json`, `translations/en.json`). Asking *"any events nearby?"* could return Texas results because the LLM either wrote a free-form query (`events near me`) that the search backend resolved geographically, or it picked a city out of thin air after the v0.5.44 prompt stripped the `friendly_label` field. Three coordinated changes close the gap globally — the plugin runs on installs across the world, some with location entities exposed and some without, so every layer fails open:
  - **Schema-level intent flag.** `web_search` gained a `near_user: bool` parameter steered by both system prompts. The LLM now signals locality intent declaratively instead of hand-crafting a place name.
  - **Two-signal injection gate.** `_maybe_inject_location` appends ` near {place}` to the query only when (intent: `near_user=True` *or* multi-lingual locality regex match) **and** (safety: a place is resolved *and* the query does not already pin itself to a place via preposition + proper noun). The regex fallback covers EN, DE, ES, FR, IT, NL, PT, PL, SV, DA, NO, FI, CS, TR, JA, ZH for installs where the LLM omits the flag. Idempotent — never appends a place that's already in the query.
  - **Heterogeneous-install location resolver.** New `LocationProvider` walks a source chain (configured location entity → `hass.config` lat/lon → nothing) and reverse-geocodes via OpenStreetMap Nominatim with disk cache + 1.1 s rate gate. When no signal resolves, the location block is omitted from the prompt entirely and `near_user` becomes a no-op rather than an excuse to invent a city. New `_geocode` module is fail-silent on network/timeout/non-200; new `_locality_tokens` module compiles per-language regex with CJK word-boundary handling.
  - **Privacy opt-out.** New `location_bias` (default on) and `location_entity` (optional) options under config/options Advanced. Disabling `location_bias` makes the resolver return `{}`, which deterministically prevents both the prompt block and the query injection — a single switch for users who don't want their coords leaving HA.

## [0.5.44] - 2026-04-25

### Fixed

- **Memory recall now works on small LLMs** (`orchestrator.py`, `tools/memory.py`, `const.py`). Memory testing on qwen3:8b revealed three independent bugs: (1) `recall` was never invoked on questions like "Wie heiße ich?" / "What is my name?" — the LLM either answered from message history or refused — leaving every saved fact invisible; (2) the `[HOME LOCATION]` block leaked the HA instance's `friendly_label` (e.g. "HomeSweetHome") into the prompt, which small models then read aloud as the user's home town; (3) `forget('...')` did a case-insensitive substring match, so a German `Vergiss, dass ich Kaffee mit Milch trinke` against an English-stored `I drink coffee with milk` removed nothing while the tool still replied "forgotten". Three-part fix:
  - Auto-inject a numbered `[USER FACTS]` block into every system prompt directly from `.ai_plugin_memory_<user_id>.json`. Small LLMs see the facts as context and answer correctly without needing a tool call. Memory section of both system prompts updated to read from the block first and only call `recall` when it is absent.
  - Strip `friendly_label=` (and its multi-line explanation) from `_build_location_block`. Country, coords, timezone remain. Eliminates the "you live in HomeSweetHome" failure mode.
  - Add `index: integer` parameter to the `forget` tool schema (1-based, matching the `[USER FACTS]` numbering). `_forget` now removes by index when present, falls back to substring on `fact`. Cross-language forget (`forget(index=3)` in any language) finally works. The `fact` argument is required as a sanity check, validated by a two-stage guard: (1) `fact` must token-overlap the user message (catches the LLM lifting a keyword from the stored entry it is hallucinating about); (2) when crude EN/DE language detection sees `fact`/`user_message` and `stored[index]` in the same language, `fact` must also overlap the stored entry — this rejects calls like `forget('drive a Ferrari', index=1)` against stored `"KL is short for Kuala Lumpur"`. Cross-language forgets (German `Vergiss Kaffee mit Milch` against English `I drink coffee with milk`) skip the second stage because token mismatch is expected. System prompts updated to prefer `index` and to refuse forgetting when the referenced fact is not in `[USER FACTS]`. Verified end-to-end on qwen3:8b: 19/19 prompts pass including M11 cross-lang forget and M13 refusal of unstored fact.

### Fixed

- **Shortcut now answers temperature for thermostat-only rooms** (`shortcuts.py`). Rooms whose only exposed temperature source is a thermostat (e.g. Tado, Nest publishing `current_temperature` on a `climate.*` entity) fell through the deterministic shortcut because `_pick_best_sensor` only matched `sensor.*` with `device_class: temperature`. The LLM tool loop then took over and frequently picked the wrong entity — `media_player.wohnzimmer_2` (state `off`), `sensor.luftreiniger_pm2_5` (PM2.5 reading), or hallucinated `climate.wohnzimmer_heizung` — because `search_entities` doesn't index by area and `friendly_name` rarely contains the room name. Added a `_pick_climate_temperature` fallback that reads the `current_temperature` attribute from any `climate.*` entity in the resolved area when the sensor lookup misses. Pure addition; bedroom / hobby-room paths that already hit a sensor remain unchanged.

## [0.5.42] - 2026-04-25

### Fixed

- **Pre-LLM shortcut now respects Assist exposure** (`shortcuts.py`). `_entities_in_area` walked the entity registry filtered only by area, ignoring each entity's `conversation.should_expose` setting. As a result, sensors that share an area with a voice satellite (e.g. `sensor.satellite1_*_temperature`, the chip's onboard reading at ~28 °C) could outrank the actual room sensor in `_pick_best_sensor` and be returned to users who had hidden them from Assist. Added an `async_should_expose(hass, "conversation", entity_id)` filter that mirrors HA's own intent / Assist pipeline visibility. Falls back to the previous behaviour on cores without `homeassistant.components.homeassistant.exposed_entities`.

## [0.5.23] - 2026-04-22

### Fixed

- **Small LLMs stop parroting `[MEMORY]` instructions as text** (`const.py`). The v0.5.22 memory block used caps-imperative phrasing like `CALL recall FIRST`, which small instruction-tuned LLMs echoed back verbatim ("CALL recall first to see if I remember…") instead of invoking the tool. Rewrote both default and voice memory blocks in descriptive prose and explicitly told the model to invoke tools silently rather than narrate them.

## [0.5.22] - 2026-04-22

### Fixed

- **LLM now calls `recall` proactively** (`const.py`). After v0.5.21 started prepending `SYSTEM_PROMPT_DEFAULT` to user-supplied custom prompts, small LLMs locked onto the default prompt's heavy entity-discovery rules and stopped invoking the `recall` memory tool — facts were written but never surfaced. Added a `[MEMORY]` block to both the default and voice system prompts explicitly directing the model to call `recall` when the user asks about their preferences, past statements, or anything depending on previously stored facts, and `remember`/`forget` on durable preference statements.

## [0.5.21] - 2026-04-22

### Changed

- **Custom system prompt now appends instead of replacing** (`orchestrator.py`). Previously, setting a custom prompt in Advanced options fully replaced both `SYSTEM_PROMPT_DEFAULT` and `SYSTEM_PROMPT_VOICE`, silently dropping the plugin's entity-discovery, grounding, context, and voice-speech rules — users writing persona/location prompts lost tool-use discipline and small LLMs started fabricating entity_ids. The custom prompt is now appended to the base (voice-compact or default) prompt with a blank line separator. Empty custom prompt behaves as before (base only). Users who intentionally stripped defaults can clear their custom prompt and re-add only the overrides they want.

## [0.5.20] - 2026-04-22

### Fixed

- **Voice replies no longer read URLs aloud** (`const.py`, `orchestrator.py`, `tools/web_search.py`). Web-search results over a voice pipeline used to surface raw `https://…` addresses into the LLM's context; small LLMs then read them back and TTS narrated every slash. Two-pronged fix: the voice system prompt now forbids reading URLs, domain names, or file paths aloud; and the `web_search` tool result is stripped of URL lines (and inline `http(s)://` tokens) before it reaches the model whenever the orchestrator is in voice mode. Typed Assist is unchanged and still gets the source URLs.

## [0.5.19] - 2026-04-22

### Fixed

- **Voice Assist now reads long-term memory** (`conversation.py`, `config_flow.py`). Previously, voice pipelines (Wyoming satellites, wake-word, TTS-initiated flows) ran without an authenticated HA user, so `context.user_id` was `None` and the `remember`/`recall` tool routed to `.ai_plugin_memory_anonymous.json` — a different file from the `.ai_plugin_memory_<user_id>.json` written by typed Assist. Facts saved from the Assist panel never surfaced over voice. The Advanced settings now include a **Voice fallback user** dropdown; when set, voice requests reuse that user's memory file. Leave empty to keep the previous anonymous behaviour.

### Notes

- Existing `.ai_plugin_memory_anonymous.json` is not auto-migrated. If you pick a fallback user and want voice to see previously saved facts, rename that file to `.ai_plugin_memory_<user_id>.json` in your HA config directory (or copy its `facts` into the user's file).

## [0.5.17] - 2026-04-22

### Fixed

- **Conversation history now resets per session** (`conversation.py`) — previously the entity overrode HA's ephemeral `conversation_id` with a stable per-user id, causing history to accumulate across every Assist session until summarisation fired. Now honours the id HA Assist provides (minting a fresh ulid when none is supplied). Long-term user facts continue to live in the `remember`/`recall` tool (`.ai_plugin_memory_<user_id>.json`), which is unchanged.

### Changed

- **README setup clarity** — added HACS prerequisite, provider URL examples per backend, Assist pipeline assignment step, and a Troubleshooting section. Documented the actual default Context Window (16384) alongside the 8 GB sweet-spot of 8192. Reordered web-search backends to put the default (Brave) first and added an API-key column with sign-up links.

## [0.1.0] - 2026-03-26

### Added

- **Integration skeleton** — Home Assistant custom component with HACS support, `manifest.json`, `hacs.json`, and GitHub release workflow
- **OpenAI-compatible provider** (`providers/openai_compat.py`) — supports Ollama, llama.cpp, LM Studio, OpenAI, and any OpenAI-compat API endpoint
- **Config flow** — 4-step setup: provider URL → model selection (auto-fetched dropdown) → web search → advanced settings; full OptionsFlowHandler for post-install reconfiguration
- **ContextManager** (`context_manager.py`) — sliding window token budget with soft/hard limits, per-conversation history isolation, and LLM-based summarization when approaching context limits
- **Orchestrator** (`orchestrator.py`) — core message-processing engine: system prompt selection (voice/custom/default), native function-calling tool loop, XML fallback tool loop for models without native tool support
- **MCP tool registry** (`tools/mcp_client.py`) — persistent MCP server connections over HTTP (streamable-http) and stdio transports, auto-reconnect with exponential backoff, tool schema aggregation
- **Web search tool** (`tools/web_search.py`) — four backends: DuckDuckGo (free), Brave Search (API key), SearXNG (self-hosted), Tavily (API key); XML fallback support
- **Voice mode** — compact system prompt when `device_id` is present (Assist pipeline) or `CONF_VOICE_MODE` toggle is set
- **Test suite** — 105 tests, 76% coverage; all core business logic modules at 100% (context_manager, orchestrator logic, providers, mcp_client, web_search)
- **AbstractProvider base class** — extensible provider interface; post-v1 Gemini and Anthropic adapters can implement without orchestrator changes

### Changed

- `tool_choice` defaults to `"auto"` instead of requiring explicit provider opt-in
- `AbstractProvider.async_chat` has a safe default implementation (wraps `async_complete`) so post-v1 providers inherit a working fallback

### Notes

- `config_flow.py` requires full `pytest-homeassistant-custom-component` fixtures; covered by integration tests, not unit tests
- Post-v1 roadmap: Gemini/Anthropic adapters (v0.2.0), semantic long-term memory, MCP server endpoint, full OptionsFlow MCP server management
