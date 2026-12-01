# Project instructions

These rules govern code you write, including requested edits to existing code. Never
apply them to evaluate existing code or flag it unprompted.

## Code style

- Prefer functional style over deep class hierarchies.
- Do not use `@staticmethod` unless the class is designed for inheritance and subclasses
  must use or override the method. Otherwise, move the logic to a module-level function.
- Make names private by default. Prefix a module, function, class, or attribute with an
  underscore unless it is clearly part of the public API.
- In a module, put the public functions, classes, and constants first. Put the private
  ones after them. Exception: put a private variable directly above the first function
  or class that uses it.

## Naming

- Use full words in names: `energy`, not `e` or `en`.
- Do not put the Python type in a name: `energies`, not `energy_list`.

## Literals

- Put a str, int, or float literal in the narrowest scope that covers all its uses:
  - One line uses it: write it inline.
  - One function uses it more than once: make it a local variable.
  - Several methods of one class use it: make it a class-level attribute.
  - Several functions or classes use it: make it a module-level constant.
- Do not make a module-level constant for a value with only one use. For two or more
  uses, first check whether an `Enum` or a class-level attribute fits better.
- Put related literals in an `Enum` (`StrEnum` or `IntEnum`). Do not use separate
  constants or a dict of literal values.
- Use a module-level tuple for a sequence of values that an `IntEnum` does not fit,
  such as `_KWEIGHTS = (0, 1, 2, 3, 4)` for a combo box.
- These rules do not apply to test modules.

```python
# Incorrect
FILTERS = {"scan": "ScanNumberFilter", "regex": "RegexFilter"}


# Correct
class Filter(StrEnum):
    SCAN = "ScanNumberFilter"
    REGEX = "RegexFilter"


class Table:
    suffix = "category"

    def name(self, group: str) -> str:
        return f"{group}_{self.suffix}"

    def path(self, group: str) -> str:
        return f"data/{group}_{self.suffix}.csv"
```

## Tooling and tests

- Make the code pass `ruff` linting and formatting.
- Put tests for `ewoksxas` in `src/ewoksxas/<package>/tests/test_<module>.py`. Put tests
  for the Orange widgets in `tests/test_<widget>_widget.py`.
- Run `pytest` after each change.
- Write functional tests for new features. Prefer real data from HDF5 files.
- Before you import a library, verify that it is in `pyproject.toml` or
  `site-packages`.
- Update the Sphinx `.rst` docs in `doc/` when public behavior changes.

## Comments

- Write a comment only when the code cannot be made clear on its own. Unclear code is a
  design fault: fix the design instead of explaining it.
- Keep a comment to one short line.
- Do not restate what the code does, describe the change you just made, or leave history
  notes.

## Docstrings

Google style
([reference](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings))
with the deviations below.

- Never write a `Returns:` section. Return type annotations cover it.
- Use `Args:`, `Raises:`, and `Attributes:` where applicable.
- Fit each `Args:`/`Raises:`/`Attributes:` entry on one line. Do not use continuation
  lines. Move the detail into the description above.
- Write entries and descriptions as complete sentences, capitalized and closed with a
  period: `index: Row index.`, not `index: row index`.
- Describe only what the object itself does. Never mention callers, downstream use, or
  the place of the object in the project.

```python
def resample(x: NDArray, y: NDArray, mode: Alignment = Alignment.INTERPOLATION):
    """Resample the spectrum onto the shared grid.

    Interpolation spans the overlap of all ranges and gives no NaN. Rebinning
    spans the union and leaves empty bins as NaN.

    Args:
        x: The 1D x values. They do not need to be sorted.
        y: The 1D y values, paired with ``x``.
        mode: The strategy to align the spectra.

    Raises:
        ValueError: If ``x`` and ``y`` differ in length.
    """
```

## Language

Applies to all prose in the repository: docstrings, comments, `doc/*.rst`,
`CHANGELOG.md`, and commit messages.

Write in Simplified Technical English. These rules come from the ASD-STE100 standard:

- Use active voice. Use the passive only when the actor is unknown or irrelevant.
- Write one idea per sentence.
- Start an instruction with the verb. Keep it to 20 words or fewer.
- Keep a description to 25 words or fewer.
- Use the same term for the same thing. Do not rotate synonyms.
- Use plain words: `use`, `start`, `before`, not `utilize`, `initiate`, `prior to`.
- Do not use idioms, slang, or filler.
- Do not use phrasal verbs: `start`, not `spin up`.
- Use the verb, not the noun form: `analyze the log`, not
  `perform an analysis of the log`.
- Stack at most 3 nouns. Unstack longer clusters with a preposition.
- Keep the subject, verb, and article. Do not drop words to shorten a sentence.
- Do not use the present perfect: `the build failed`, not `the build has failed`.
- Put 3 or more steps or conditions in a list.

These project rules apply in addition:

- Use American spelling and word choices (`normalize`, `color`, `center`).
- Avoid the possessive apostrophe-s: write `the type of the column`, not
  `the column's type`.
- Do not use contractions: write `do not`, not `don't`.
- Avoid em-dashes. Use a colon, a comma, parentheses, or a spaced hyphen ( - ).
- Do not use semicolons. Split the sentence in two.
- Do not use marketing adjectives such as `seamless`, `robust`, or `powerful`.
- When you shorten text, keep every fact, number, condition, and hedge.
- Do not add a cause, frequency, or mechanism that you did not establish.
- Use Oxford commas.

If a rule is unclear, read
<https://en.wikipedia.org/wiki/Simplified_Technical_English>.
