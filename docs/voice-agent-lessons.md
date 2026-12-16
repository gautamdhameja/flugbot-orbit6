# Building voice agents: what to look for

Lessons from building the SpreeAir rebooking hotline (LiveKit + Deepslate Opal). Each point names the problem we
actually hit and what fixed it. They are grouped by area; nothing is repeated across groups.

## 1. Turn-taking and listening

- **The agent hears itself.** Echo of the agent's own voice, a cough or a "mhm" was taken as an interruption, so
  the agent cut itself off mid-sentence. Gate caller audio while the agent speaks: only let it through after it has
  been loud enough for long enough (we use about -32 dBFS for 400 ms), and send silence of the same length
  otherwise, so timing stays intact.
- **Silence before answering decides whether the agent interrupts.** A short end-of-speech timeout cuts people
  off when they pause mid-sentence; a long one feels slow. About one second worked for stressed callers spelling
  names and numbers. Make it a setting, because the right value depends on the line and the audience.
- **Noise is not an answer.** Filler words ("äh", "um", "okay") and background sounds were passed to tools as names.
  Strip filler before using an answer, and do not count an empty or filler-only answer as an attempt.
- **Say in the prompt how to take turns.** One question at a time, then stop and wait; never answer a question
  the caller has not finished; never fill silence with chatter. The model follows these rules far better when they
  are stated explicitly.
- **Greet without inference.** Speaking a fixed greeting as soon as the caller's audio is connected removes the
  first, most noticeable delay.

## 2. Audio quality

- **The output stream arrives in bursts.** Choppy and stuck audio came from playing frames the moment they
  arrived. A small jitter buffer (about 200 ms), re-chunked to steady 20 ms frames, removed every gap in our tests.
  Log when the buffer runs dry so you can tell network problems from model problems.
- **Volume drifts between and within calls.** Level the agent's output to a fixed target (about -20 dBFS for a
  phone line), with gain changes ramped across each frame and capped by a peak limit. A sudden gain jump clicks; an
  uncapped ramp clips on a loud start after a quiet passage.
- **Pin the voice.** Use a fixed voice ID and model version, so the agent sounds the same on every call.

## 3. Conversation design

- **Stay on topic.** Callers drift into small talk ("what's the weather", "are you a robot?"). Decline politely
  in one sentence and steer back to the task; give the model a few examples of how.
- **Be firm on policy, not apologetic into concessions.** Without clear limits the model offered things the rules
  do not allow. State what is and is not possible, and show it saying no.
- **Ask before acting, and enforce it.** The agent booked flights without the caller agreeing. Make it propose one
  concrete option, wait for a clear yes, offer the others on a no, and block the write in code until a yes was
  heard. A hang-up before the yes must leave nothing booked.
- **Announce what you are doing.** Silence while a tool runs sounds like a dropped call. Put a short example
  sentence in each tool description ("I'll look up your booking.") and say it before calling.
- **Speak for the ear.** Times, flight numbers and codes must be said as words, exactly as the tool returned them
  ("nineteen thirty-five", never "around seven"). Internal IDs and codes stay internal.
- **Follow the caller's language.** Greet bilingually, then continue in whatever the caller speaks, including the
  names of places in that language.
- **The latest answer wins.** Callers correct themselves ("sorry, I meant …", a spelled name). Always act on the
  latest version, and treat corrections as normal, not suspicious.
- **Mind the difference between similar facts.** The agent mixed up departure and arrival times. Name each field
  clearly in the tool result and say which one to read out.
- **End calls deliberately.** After the caller says thanks or goodbye and nothing is open, say goodbye and hang
  up after a short grace period, but not if the agent just asked a question. Leaving the line open after a
  goodbye feels broken.

## 4. Identity and data scope

- **Ask for as little as possible, and nothing that does not identify.** Asking for first name, last name and
  destination without a booking reference sent the agent into loops. Define exactly which facts identify a caller
  (here: booking reference and last name), say clearly when one is missing and where to find it, and stop there.
- **Never reveal before verifying.** A lookup must not return the name or any details; only the second check (last
  name) unlocks them. Otherwise anyone with a guessed reference learns who it belongs to.
- **Confirm, do not interrogate.** After verification, read back a detail the caller did not give (first name,
  destination) as a confirmation, and give a way out ("that's not me") that blocks the booking in code.
- **Limit attempts and give no hints.** Three tries for the last name, then lock, without saying how close the
  answer was. A first name given by mistake should not cost a try.
- **Match names like a listener, not like a database.** Speech recognition picks one of many spellings (Mayr,
  Meyer, Maier). Compare spoken names phonetically (we use Kölner Phonetik) and accept spelled letters.
- **One caller, one passenger.** Refuse any second booking in the same call. Enforce scope in the tools, not only in
  the prompt.

## 5. Tools and correctness

- **Check business rules in code before calling the API.** The model booked cancelled flights and showed flights
  with no seats left. Filter options in the tool and refuse invalid writes there; the prompt alone is not enough.
- **Read the live rules, not your assumptions.** The rules changed mid-event (hotel stop, reserved priority seats,
  lounge for gold customers). Load them per call, detect what they say, and enforce them in the tools.
- **Verify every write.** After a POST, read the record again from the API and report what actually changed. Only
  say "done" when the result confirms it; a provisional or timed-out result is never "done".
- **Make tools return guidance, not just data.** A result that says what to do next ("ask for the last name, then
  call verify_last_name") steers the model far more reliably than a bare status code.
- **Never invent.** The agent made up flights and hotel details. Every fact it says must come from a tool result
  in this call; say so in the prompt and show a wrong example.
- **Keep the last resort last.** The agent offered a human callback too early. Order the options in the prompt and
  in tool results, and offer the hand-off only when the tools cannot solve the problem.
- **Respect rate limits.** The API allowed few requests. Cache reads within a call, keep requests per tool low, and
  back off on 429.

## 6. Live state and concurrency

- **The world changes during the call.** Flights get cancelled and seats fill up while the caller is talking.
  Re-check the passenger, flights and rules periodically and tell the agent what changed since it last looked.
- **Check right before you act.** Between offering a flight and booking it, the flight can fill up. Re-read the flight
  just before the write, and re-read after a failure to give the caller current options.
- **Each change is reported once.** Track what the agent was already told, so the same update is not repeated.

## 7. Hand-off and records

- **Something must happen in the system.** The measure of a call is the audit log, not the conversation. Every
  successful call should end in a booking, voucher, hotel or callback request.
- **Hand-off notes are summaries, not transcripts.** A colleague needs what the caller asked for, what was done and
  what is open, plus a link to the full transcript. Have the model write the note from the call, with the facts
  added by code, and fall back to a code-built note if the model fails.
- **Log one file per call.** Keep transcript, tool calls and outcomes together; it is what you debug with, and
  what the dashboard reads.
- **Transcripts duplicate easily.** Speech transcription sends interim and final versions of the same segment.
  Update lines by segment ID instead of appending each version.

## 8. Platform quirks

- **Put the task in the right field.** With Deepslate's `query_conversation`, a task passed as `prompt` was ignored;
  the same task as `instructions` worked.
- **Experimental features have side effects.** Speculative tool calls may start on a half-finished sentence, so allow
  them only for read-only tools whose arguments cannot be partial. Provisional "still running" answers also apply to
  booking tools, so leave them off when writes must be confirmed.
- **Server-side errors are not always fatal.** The plugin treated every server error as unrecoverable and closed the
  call. Wrap the session so a single error does not end the conversation.
- **Room lifecycle needs handling.** Keep the room open while the agent finishes its last sentence, and clean up
  (write the hand-off, delete the room) when either side leaves.

## 9. Secrets and setup

- **One source for keys.** Read keys and settings only from one local file that overrides the shell, so a stale
  exported variable can never win. Commit only an empty template.
- **Never paste keys into chat or logs.** Check whether a key is set, never print its value; scan history before
  pushing.
- **Ignore what holds caller data.** Call logs and transcripts contain personal data; keep them out of the repository.

## 10. Testing

- **Test against the real API, but carefully.** Writes are real and cannot be undone; run them deliberately, on
  test passengers, and verify them in the audit log.
- **Simulate the audio cases.** Synthetic echo, coughs, short "mhm"s and real interruptions are cheap to generate
  and catch barge-in regressions without a call.
- **Test the conversation paths offline.** A fake API lets you run identification, confirmation, declines and
  hang-ups before a booking in seconds.
- **Then call it yourself.** Timing, voice quality and how the agent handles hesitation only show up in a real
  call. Every change to turn-taking or audio needs one.
