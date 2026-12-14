# Contributing to OF-S³

Contributions are welcome: bug reports, corrections, tests, documentation and code. Please read this page before you
open a pull request.

## Before you start

- **Bugs and questions:** open an issue. Do not paste API keys, `.env.local` contents, Street View images or anything
  built from their pixels into an issue or a pull request.
- **Security problems:** never in a public issue. Follow `SECURITY.md`.
- **Larger changes:** open an issue first to discuss the approach, so your work is not wasted.

## How the code is licensed, and what that means for your contribution

The code in this repository is licensed to the public under the **PolyForm Noncommercial License 1.0.0** (`LICENSE`). The
author may also grant separate commercial licences to the same code.

So that this remains possible for code that includes your work, every contribution is made under the **Contributor
License Agreement in `CLA.md`**. In plain words (the agreement itself is what counts):

- **You keep the copyright** in your contribution and can use it in any other way you like (CLA Section 2.1(a)).
- You give the author a non-exclusive licence to use and distribute your contribution as part of this software, with the
  right to license it to others, **including under commercial licences** (Sections 2.1(b), 2.2 and 2.3).
- In return, **the author must always also license your contribution to the public under the licence this software
  uses on the day you submit it**, today the PolyForm Noncommercial License 1.0.0 (Section 2.3). Your contribution
  can never become available only under commercial terms.
- You also grant the author a licence under any patent claims you hold that cover your contribution (Section 2.2), and,
  where moral rights apply, you waive them against the author and the author's licensees as far as the law allows
  (Section 2.4).
- You confirm that the contribution is yours to give, and that no employer or other party has a claim that the
  agreement would breach (Section 3). If you are an employee, or a student or researcher whose institution may own your
  work, check with them before you contribute.

## Contributor License Agreement

To accept the agreement, put the following statement, unchanged, in the description of your **first** pull request,
posted from your own GitHub account:

> I have read the Individual Contributor License Agreement for OF-S³, version 1.0, in `CLA.md` of this repository, and I
> agree to it for this contribution and for every future contribution I submit to this repository.

That statement is your electronic submission of the agreement. Your GitHub account name and the date of the pull request
record who accepted it and when, and they are public. A pull request without the statement cannot be merged.

Only individual contributors can accept this agreement. A company or other organisation that wants to contribute should
open an issue first: no agreement for organisations exists yet.

## Work you did not write

Do not submit code, data, images or text written by someone else as part of your contribution. If you think such work
should be included, open an issue that names the work, its author, where it comes from and its licence, and mark it
"Not a Contribution". The author decides whether and how it can be used.

## Pull request checklist

- One topic per pull request, with a clear description of what changes and why.
- The test suite passes: `pytest -q` (see "2. Check the install" under "Try it" in `README.md`).
- New behaviour comes with a test, and the module's docstrings are updated when its behaviour changes.
- No API key, `.env.local`, Street View image, model weight or other third-party file is added (see
  `THIRD_PARTY_NOTICES.md`).
- The first pull request carries the Contributor License Agreement statement above.
