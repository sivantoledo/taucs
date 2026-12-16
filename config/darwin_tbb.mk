#
# Use TBB (C++ wrapper in src/taucs_tbb.cpp), with Homebrew tbb
# usage: ./configure variant=_tbb module=TBB
# Claude, Dec 2026
#

CXX       = clang++
CXXFLAGS  = -O3 -std=c++17 -I$(BREW)/include
CXXOUTFLG = $(COUTFLG)

# the C++ runtime is needed because we link with $(CC)
LIBTBB    = -L$(BREW)/lib -ltbb -lc++
