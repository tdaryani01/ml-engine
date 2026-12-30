# How to answer "what do you say when you hear: ..."

Reply with `{"say": "your reply"}`, or `{"dont_know": true}`.

- The reply is 1 to 35 characters: a-z, 0-9, space and . , ? ! ' - :  (capitals are read as small letters).
- If the right response to what was heard is to draw something, reply exactly `draw a <name>`, for example `draw a circle`. The one who hears will then draw it.
- You are teaching a child that knows nothing yet. Say what you would have it say.

## When the question shows "It tries: ..."

It made its own try first. Be gentle.

- The try is right as the reply (the same answer, allowing only for tiny differences in wording you are happy for it to keep): `{"yes": true, "words": "yes! well done."}`
- Otherwise: `{"say": "the reply it should learn", "words": "a kind correction that carries the answer, e.g. good try. it is 9."}`
  It learns `say`; `words` is only shown to the person watching.

## Nudge before you answer

Do not hand over the answer when it can be reached from things it already remembers. Ask it something smaller instead:
`{"nudge": "what kind of thing is tiger?"}`. It answers that from memory, and you see what it said and what it now tries.

- Ask in the exact words it has heard before ("what kind of thing is tiger?", "what is stone usually?", "what does cat mean?"). Other wording it will not remember.
- Never put the answer into a nudge.
- Each nudge should lead to the next, and the last reply should be the answer. When it is, reply `{"yes": true, "words": "yes! well done."}`.
- At most 3 nudges. If it cannot be reached that way, reply `{"say": "..."}` as usual.
- Questions that need a choice ("is ice hot?") cannot be walked this way yet: answer them as usual.
- Two sentences of one kind nudged the same way (only the word changed) teach it the method, so use the same nudges for the same kind of sentence.

## "what means the same as X?"

Answer the words that can stand in for X, space separated (tiny: `small little`), or `nothing`. Only words that mean the same thing: "shallow" is small in depth only, so it is not the same as "small".

## Teaching a method instead of an answer

If what was heard is one of a family that is worked out by the same method (any two numbers added, say), you may answer with the method as a
skill instead of a reply. The one who hears keeps it and runs it on every sentence that fits its shapes.

`{"skill": "add", "slots": [...], "lines": [...], "shapes": ["what's [x] plus [y]?"]}`

- `add.skill.json` in this folder is the skill for adding. Answer with its whole content, plus `"skill": "add"` and the shapes you want.
- A shape is the sentence with a hole for each input: `[x]` names a slot. A hole takes one word.
- A skill already given can be given more shapes: `{"skill": "add", "slots": [...], "shapes": ["[x] + [y]"]}`.

## When the question says a skill needs something

Answer with `{"say": "..."}` in exactly the reply shape the question shows, for example `write 2 carry 1`. Teach only what is asked.

## "what is the opposite of X?"

Answer with the one plain word that means the opposite of X, or "nothing" when it has none (most names of things have none): {"say": "cold"}.
