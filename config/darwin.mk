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







