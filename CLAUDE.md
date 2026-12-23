# CLAUDE.md — TAUCS

TAUCS is a C library of sparse linear solvers (Sivan Toledo, with Doron Chen and
Vladimir Rotkin), originally written 2001–2003. Current work is to get version 2.2
to build and run on modern systems (Linux, macOS, Windows),
fix bugs and security issues, and modernize carefully. The original algorithms
and numerical behavior must be preserved.

## Documentation

- The user manual is `doc/taucs.pdf`.
  Read it with `pdftotext -layout doc/taucs.pdf -`. Chapter 2 covers the
  configuration/build system, variants and the test script; later chapters
  document the API.
- Its source is `doc/taucs.lyx` (LyX 2.5 format; imported from the 2003 CVS
  archive, see `CVS_IMPORT.md`), with `doc/title.eps` (title page) and
  `doc/taucs.bib` (bibliography, only the cited entries). Edit it with LyX,
  not by hand. The committed `doc/taucs.pdf` is the original 2003 build;
  regenerate it only when the manual's content changes.
- Building the manual needs LyX 2.5 or later (`brew install --cask lyx` on
  macOS) and a TeX distribution with `pdflatex` and `bibtex` (e.g. MacTeX or
  TeX Live). From the repository root:

  ```
  lyx -batch -E pdf2 /tmp/taucs.pdf doc/taucs.lyx    # build into /tmp
  lyx -batch -E pdf2 doc/taucs.pdf  doc/taucs.lyx    # replace the manual
  ```

  `-E pdf2` runs pdflatex and bibtex in a temporary directory, so nothing
  but the named PDF is written. The output should be 29 pages with no
  undefined citations. The preamble uses the commercial Minion font only if
  `minion.sty` is installed (the 2003 PDF, 30 pages, used it); otherwise the
  text is in Computer Modern with Euler math. To see LaTeX errors, export the
  LaTeX instead (`mkdir /tmp/m; lyx -batch -E pdflatex /tmp/m/taucs.tex
  doc/taucs.lyx`, which also copies `taucs.bib` and the title image) and run
  `pdflatex`, `bibtex`, `pdflatex`, `pdflatex` in `/tmp/m`.
- `doc/cilk-mf.pdf` describes the Cilk-parallel multifrontal factorization.
- `README.md` has the version history, feature list and license.

## Repository layout

- `src/` — the library. `taucs.h` is the public header, `taucs_private.h`
  internal. Most files are compiled several times: once per numeric type, with
  `-DTAUCS_CORE_DOUBLE`, `_SINGLE`, `_DCOMPLEX` or `_SCOMPLEX` (objects
  `foo_D.o`, `foo_S.o`, `foo_Z.o`, `foo_C.o`), and once with
  `-DTAUCS_CORE_GENERAL` (`foo.o`) for type-independent code. The type macros
  are set up in `taucs.h`. Check which instantiation a piece of code belongs
  to before editing it.
- `progs/` — test and driver programs. Each one embeds a `TAUCS_CONFIG_BEGIN …
  TAUCS_CONFIG_END` block that tells the configurator which modules it needs.
- `external/src/` — bundled third-party code: AMD (Fortran and f2c'ed C),
  COLAMD, genmmd, readhb. Avoid modifying it unless necessary.
- `config/` — per-platform makefile fragments, `<OSTYPE>.mk`, plus variants
  such as `linux_mkl.mk` and `linux_cilk.mk`. `std.mk` holds shared rules.
- `configurator/` — `taucs_config.c`, a small C program that generates the
  makefile and the configuration header from the selected modules.
- `matlab/` — MATLAB helper scripts for the out-of-core solver.

## Building

Prerequisites: a C compiler, BLAS, LAPACK, METIS 5.x and gfortran (for
libgfortran).
- Ubuntu/Debian: `apt install libblas-dev liblapack-dev libmetis-dev gfortran`
- macOS: `brew install metis gcc`. BLAS/LAPACK come from the Accelerate framework.

```
./configure          # determines OSTYPE, builds configurator, writes the makefile
make                 # builds lib/<OSTYPE>/libtaucs.a and bin/<OSTYPE>/{direct,iter,taucs_run}
```

- `OSTYPE` is normalized by `configure`: `linux`, `darwin` (the Darwin version
  suffix is stripped), `win32`, etc. Output goes to `obj/<OSTYPE><variant>/`,
  `lib/…`, `bin/…`, `build/…`.
- Useful configure options: `module=!METIS` (build without METIS), `variant=_name`
  (uses `config/<OSTYPE>_name.mk` on top of `<OSTYPE>.mk`), `in=file`,
  `interactive`, `help`.
- To build a single program: `./configure in=progs/foo.c`, then
  `make -f build/<OSTYPE>/makefile`.
- Windows: `configure.bat`, then `nmake`. It currently builds without METIS.
- Generated files (do not commit): the top-level `makefile`, `build/`, `obj/`,
  `lib/`, `bin/`, `configurator/configurator`, `testscript.log`.

## Testing

```
./testscript         # or: ./testscript module=!METIS
grep -E "TEST (PASSED|FAILED)" testscript.log
```

Each test reconfigures and rebuilds from scratch for its own program, so a run
takes a few minutes. Arguments are passed through to `configure`.

Expected baseline: all tests pass. `test_cilk_snmf` needs neither Cilk nor
TBB: it tests the multifrontal factorization, which is serial C in a plain
build and parallel in a Cilk or TBB build. Until Dec 2026 it always crashed
(unallocated vectors), which was wrongly blamed on a missing `cilk.h`.
Configure-time errors from `progs/taucs_cilk_test.c` and `progs/taucs_tbb_test.cpp`
are expected when Cilk or TBB is not available.

`testscript` and `testscript.bat` are generated by `progs/mktestscript.sh`. To
change the tests, edit that script and regenerate; don't hand-edit `testscript`.

## C code style

Don't reformat untouched code.

Match the style of Sivan's code (e.g. `taucs_linsolve.c`, `taucs_ccs_io.c`,
`taucs_ccs_ops.c`), not the files by other authors (`taucs_gremban.c`,
`taucs_vaidya.c`), which put opening braces on their own lines.

- Opening braces go at the end of the line with the `if`, `for`, `while`,
  `switch` or function header: `if (x) {`, `int f(int n) {`.
  In older files, function bodies open with `{` in column 0 under the header;
  leave those as they are, but use the same-line form in new code.
- `} else {` and `} else if (...) {` on one line.
- Single-statement bodies usually have no braces, either on the same line
  (`if (lc > ln && cmd[ln] == '.') return 0;`) or on the next line, indented.
  Short compound bodies may be written on one line:
  `if (i==p) { *x = ...; return 1; }`.
- Indentation is 2 spaces per level, as produced by emacs: runs of 8 columns
  are tabs (tab width 8). Don't convert existing tabs to spaces or vice versa.
- Pointer declarations attach the `*` to the type: `int* colptr`,
  `taucs_ccs_matrix** L`. Several variables of one type can share a
  declaration line: `int i,j,n;`.
- Spacing: a space after `if`/`for`/`while` and around `=` in assignments, but
  loop headers and index arithmetic stay compact: `for (i=0; i<n; i++)`,
  `colptr[j+1]`, `cmd+ln+2`. Function arguments are separated by commas
  without spaces: `taucs_dccs_split(A,L,R,p)`, `strncmp(cmd,name,ln)`.
- `return x;`, not `return(x);`. Use `NULL` for null pointers.
- Comments: C-style `/* ... */` only, no `//`. Short, lowercase,
  informal comments. Sections are separated by banner comments:
  /*********************************************************/
  /* argument parsing                                      */
  /*********************************************************/
- `const` is rarely used; don't add it to existing interfaces.
- Memory goes through `taucs_malloc`/`taucs_free`; errors are reported with
  `taucs_printf(...)`, followed by freeing partial allocations and returning
  an error value or NULL.
- Type-specific functions are written once and named with `taucs_dtl(name)`.
  Type-independent dispatchers sit inside `#ifdef TAUCS_CORE_GENERAL`.

## Conventions

- C99 is the current baseline (`-std=c99` in `config/linux.mk`). 
- In `config/*.mk`, historical settings are kept and overridden by later lines,
  with a dated comment (e.g. `# Sivan Feb 2025`). Follow the same pattern
  rather than deleting old settings, unless asked to clean up.
- Keep platform-specific code behind `OSTYPE_*` macros or `#ifdef`s
  (e.g. win32 `mkdir`).
- Make small, focused changes, one logical fix per commit. The maintainer reviews
  diffs in Eclipse (EGit) and emacs (magit), so keep diffs minimal and readable.
  No mass reformatting, and no renames mixed with fixes.
- Commit messages: a one-line summary of what was fixed and why. Changes made
  by Claude have been marked as such ("Claude fix …").
- Don't commit or push unless asked. Work on a branch for anything non-trivial.

## Priorities and cautions

- Do not change numerical algorithms, pivoting, ordering, or default parameters
  without explicit discussion; correctness and reproducibility come first.
- Security hardening of the matrix readers (`taucs_ccs_io.c`, Harwell-Boeing
  reading) is ongoing. Validate file input before using it; reject malformed files.
- The out-of-core code (`taucs_ccs_ooc_*`, `taucs_ooc_io.c`) relies on
  `taucs_available_memory_size`, which was fixed for modern 64-bit OSs where
  malloc only reserves memory. Be careful with memory-size assumptions there.
- Watch for 32-bit assumptions (int vs. size_t, file offsets > 2 GB), old
  PowerPC/IRIX/Solaris-specific code, and Fortran/C name-mangling (underscore)
  issues when linking BLAS/LAPACK.

## Known issues / TODO

- `configure` contains a duplicated block (the IRIX and linux-gnu OSTYPE
  checks appear twice, with a stray comment fragment). Harmless but should be cleaned up.
- Many compiler warnings remain (unused variables, unchecked `fscanf` return
  values in `progs/`).
- README still says "current version (1.0)" in the feature list, and the old
  Availability section is obsolete.
