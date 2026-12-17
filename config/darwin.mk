#########################################################
# macOS (Darwin), Apple Silicon or Intel, with Homebrew #
#########################################################
OBJEXT=.o
LIBEXT=.a
EXEEXT=
F2CEXT=.f
PATHSEP=/
DEFFLG=-D

BREW      := $(shell brew --prefix)

CC        = clang
CFLAGS    = -O3 -I$(BREW)/include
COUTFLG   = -o ./

FC        = gfortran
FFLAGS    = -O3
FOUTFLG   = $(COUTFLG)

# Claude Dec 2026: C++ (TBB wrapper and test); clang defaults to C++98 for .cpp
CXX       = clang++
CXXFLAGS  = -O3 -std=c++17 -I$(BREW)/include
CXXOUTFLG = $(COUTFLG)

LD        = $(CC)
LDFLAGS   = -O3
LOUTFLG   = $(COUTFLG)

AR        = ar -cr
AOUTFLG   =

RANLIB    = ranlib
RM        = rm -rf

LIBBLAS   = -framework Accelerate
LIBLAPACK =
LIBMETIS  = -L$(BREW)/lib -lmetis

LIBF77    = -L$(BREW)/lib/gcc/current -lgfortran
LIBC      = -lm
#########################################################







