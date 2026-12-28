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

## Teaching a method instead of an answer

If what was heard is one of a family that is worked out by the same method (any two numbers added, say), you may answer with the method as a
skill instead of a reply. The one who hears keeps it and runs it on every sentence that fits its shapes.

`{"skill": "add", "slots": [...], "lines": [...], "shapes": ["what's [x] plus [y]?"]}`

- `add.skill.json` in this folder is the skill for adding. Answer with its whole content, plus `"skill": "add"` and the shapes you want.
- A shape is the sentence with a hole for each input: `[x]` names a slot. A hole takes one word.
- A skill already given can be given more shapes: `{"skill": "add", "slots": [...], "shapes": ["[x] + [y]"]}`.

## When the question says a skill needs something

Answer with `{"say": "..."}` in exactly the reply shape the question shows, for example `write 2 carry 1`. Teach only what is asked.
