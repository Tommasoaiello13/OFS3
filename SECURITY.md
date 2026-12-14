# Security policy

## Reporting a vulnerability

Please report security vulnerabilities **privately**, through GitHub private vulnerability reporting: open the
repository's **Security** tab and choose **Report a vulnerability**. Do not open a public issue, pull request or
discussion about a vulnerability before it is fixed.

Include, as far as you can:

- the affected file, function or command, and the version or commit;
- the steps to reproduce, and what an attacker could achieve;
- any suggested fix.

Never include a real API key, the contents of a `.env.local` file, Street View images or personal data in a report.
If a key was exposed, revoke it in your Google Cloud console first.

Replies are given through the same private report. This is a research project maintained by one person: no response
time is guaranteed, and fixes are made on the default branch.

## Scope

In scope:

- The Python package in this repository.
- The **live map**: the local web server (`live_map/server.py`), which binds to `127.0.0.1`, and its page,
  including the checks on the `Host` and `Origin` headers that keep other web pages from writing to or reading from the
  run folder.
- **API key handling**: how the Google Maps Platform API key is read from the environment or `.env.local`, and any path
  by which the package could write it to a log, a run record, an output file or a URL that is shown or stored.
- **Downloaded files**: the size and SHA-256 checks on model weights, and the handling of files read from the cache or
  the data directory.

Out of scope (report these to their owners):

- Vulnerabilities in third-party models, Python dependencies, Google services or the map services the live map loads
  (`THIRD_PARTY_NOTICES.md`).
- Exposing the live map server on a network interface other than `127.0.0.1` by modifying the code.
- Misuse of your own API key, or charges on your own Google Cloud account.
