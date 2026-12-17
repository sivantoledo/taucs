#
# Use TBB (C++ wrapper in src/taucs_tbb.cpp), with Homebrew tbb
# usage: ./configure variant=_tbb
# The C++ compiler (CXX, CXXFLAGS) is set in darwin.mk.
# Claude, Dec 2026
#

# the C++ runtime is needed because we link with $(CC)
OSTYPE_VARIANT_LIBS = -L$(BREW)/lib -ltbb -lc++
