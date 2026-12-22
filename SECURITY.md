# Security

The C runtime reads `.wgl` files that may come from anyone, so a file that makes `wgl_open`, `wgl_run` or the learning calls read or write outside the memory they were given is a security bug. So is a file that `wgl_open` accepts and the runtime then runs differently from `waggle.interp`, and a "proved" from `waggle.prove` that some input in the set breaks.

To report one, open an issue titled "security" with no details, and we will arrange a private channel. Please include, once asked: the file (or the code that makes it), what happens, and the compiler and flags.

What is checked on every change: `tests/test_runtime_damage.py` runs damaged files under AddressSanitizer and UBSan, and random programs are compared between C and Python (DESIGN.md, sections 9 and 10).
