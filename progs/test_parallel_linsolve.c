/*********************************************************/
/* TAUCS                                                 */
/* Test of the parallel (Cilk or TBB) multifrontal LL^T  */
/* factorization through taucs_linsolve. Claude Dec 2026 */
/*********************************************************/
/*

TAUCS_CONFIG_BEGIN
TAUCS_CONFIG_DEFAULT OFF
TAUCS_CONFIG BASE
TAUCS_CONFIG CILK
TAUCS_CONFIG DREAL
TAUCS_CONFIG DCOMPLEX
TAUCS_CONFIG FACTOR
TAUCS_CONFIG LLT
TAUCS_CONFIG OOC_LLT
TAUCS_CONFIG INCOMPLETE_CHOL
TAUCS_CONFIG VAIDYA
TAUCS_CONFIG METIS
TAUCS_CONFIG GENMMD
TAUCS_CONFIG COLAMD
TAUCS_CONFIG AMD
TAUCS_CONFIG MALLOC_STUBS
TAUCS_CONFIG MATRIX_GENERATORS
TAUCS_CONFIG AD_HOC_TEST
TAUCS_CONFIG_END

*/

/*
  usage: test_parallel_linsolve [m]   (an m-by-m-by-m mesh, default 30)

  Run by testscript; to run it alone:
    ./configure variant=_tbb in=progs/test_parallel_linsolve.c
    make -f build/<OSTYPE>_tbb/makefile
  Without a Cilk or TBB variant it tests the serial code.

  Solves through taucs_linsolve with the multifrontal LL^T
  factorization, for several thread counts (taucs.cilk.nproc):
  - a double-precision 3D mesh (positive definite);
  - a complex hermitian positive definite matrix with the
    same structure;
  - the double matrix made indefinite, 20 times, since a race
    may not show up in every run.
  The test fails (returns 1) if a positive definite solve
  returns an error or a relative forward error above 1e-8,
  or if an indefinite matrix is factored without an error.
  A crash also fails it. The differences between solutions
  computed with different thread counts are only printed:
  the order of the extend-add operations depends on the
  schedule, so they legitimately differ in the last digits.
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include "taucs.h"

static double wtime(void) {
  struct timeval t;
  gettimeofday(&t,NULL);
  return t.tv_sec+1e-6*t.tv_usec;
}

static int solve(taucs_ccs_matrix* A, void* X, void* B, int nproc, double* secs) {
  void* F = NULL;
  char  nb[64];
  char* opts[] = { "taucs.factor.LLT=true", "taucs.factor.mf=true",
		   "taucs.factor.ordering=metis", nb, NULL };
  double t;
  int rc;

  sprintf(nb,"taucs.cilk.nproc=%d",nproc);
  t = wtime();
  rc = taucs_linsolve(A,&F,1,X,B,opts,NULL);
  *secs = wtime()-t;
  if (F) taucs_linsolve(NULL,&F,0,NULL,NULL,NULL,NULL);
  return rc;
}

/* a positive definite solve must succeed with a small error */
static int check_spd(char* type, int nproc, int rc, double relerr) {
  if (rc != TAUCS_SUCCESS) {
    printf("FAILED: %s nproc=%d, taucs_linsolve returned %d\n",type,nproc,rc);
    return 1;
  }
  if (!(relerr <= 1e-8)) { /* also catches NaN */
    printf("FAILED: %s nproc=%d, relative error %.2e is too high\n",type,nproc,relerr);
    return 1;
  }
  return 0;
}

int main(int argc, char* argv[]) {
  int m = argc > 1 ? atoi(argv[1]) : 30;
  int nps[] = { 1, 2, 4, 8, -1 };
  int k,i,j,n,rc;
  int failures = 0;
  double secs;
  taucs_ccs_matrix* A;
  taucs_ccs_matrix* Z;
  double* X;
  double* B;
  double* Y;
  double* Y1;
  taucs_dcomplex* ZX;
  taucs_dcomplex* ZB;
  taucs_dcomplex* ZY;

  A = taucs_ccs_generate_mesh3d(m,m,m);
  if (!A) { printf("matrix generation failed\n"); return 1; }
  n = A->n;
  X  = (double*) malloc(n*sizeof(double));
  B  = (double*) malloc(n*sizeof(double));
  Y  = (double*) malloc(n*sizeof(double));
  Y1 = (double*) malloc(n*sizeof(double));
  if (!X || !B || !Y || !Y1) { printf("allocation failed\n"); return 1; }
  for (i=0; i<n; i++) X[i] = (double) rand()/RAND_MAX;
  taucs_ccs_times_vec(A,X,B);

  /* double, several thread counts */
  for (k=0; k<5; k++) {
    double err=0, nx=0, d=0;
    for (i=0; i<n; i++) Y[i] = 0.0;
    rc = solve(A,Y,B,nps[k],&secs);
    for (i=0; i<n; i++) { err += (Y[i]-X[i])*(Y[i]-X[i]); nx += X[i]*X[i]; }
    if (k==0) memcpy(Y1,Y,n*sizeof(double));
    for (i=0; i<n; i++) if (fabs(Y[i]-Y1[i]) > d) d = fabs(Y[i]-Y1[i]);
    printf("DOUBLE   nproc=%2d rc=%d time=%.3f relerr=%.2e maxdiff(vs nproc=1)=%.2e\n",
	   nps[k],rc,secs,sqrt(err/nx),d);
    failures += check_spd("DOUBLE",nps[k],rc,sqrt(err/nx));
  }

  /* complex hermitian: imaginary parts on the off-diagonals, shifted diagonal */
  Z = taucs_ccs_create(n,n,A->colptr[n],TAUCS_DCOMPLEX|TAUCS_HERMITIAN|TAUCS_LOWER);
  ZX = (taucs_dcomplex*) malloc(n*sizeof(taucs_dcomplex));
  ZB = (taucs_dcomplex*) malloc(n*sizeof(taucs_dcomplex));
  ZY = (taucs_dcomplex*) malloc(n*sizeof(taucs_dcomplex));
  if (!Z || !ZX || !ZB || !ZY) { printf("allocation failed\n"); return 1; }
  memcpy(Z->colptr,A->colptr,(n+1)*sizeof(int));
  memcpy(Z->rowind,A->rowind,A->colptr[n]*sizeof(int));
  for (j=0; j<n; j++)
    for (i=A->colptr[j]; i<A->colptr[j+1]; i++)
      Z->values.z[i] = (A->rowind[i]==j)
	? taucs_zcomplex_create(A->values.d[i]+1.0,0.0)
	: taucs_zcomplex_create(A->values.d[i],0.1);
  for (i=0; i<n; i++)
    ZX[i] = taucs_zcomplex_create((double) rand()/RAND_MAX,(double) rand()/RAND_MAX);
  taucs_ccs_times_vec(Z,ZX,ZB);
  for (k=0; k<5; k++) {
    double err=0, nx=0, e;
    for (i=0; i<n; i++) ZY[i] = taucs_zcomplex_create(0.0,0.0);
    rc = solve(Z,ZY,ZB,nps[k],&secs);
    for (i=0; i<n; i++) {
      e    = taucs_zabs(taucs_zsub(ZY[i],ZX[i]));
      err += e*e;
      e    = taucs_zabs(ZX[i]);
      nx  += e*e;
    }
    printf("ZCOMPLEX nproc=%2d rc=%d time=%.3f relerr=%.2e\n",nps[k],rc,secs,sqrt(err/nx));
    failures += check_spd("ZCOMPLEX",nps[k],rc,sqrt(err/nx));
  }

  /* indefinite: negative diagonal entries; the factorization must */
  /* return an error (and not crash), with every thread count       */
  for (j=0; j<n; j+=n/7)
    for (i=A->colptr[j]; i<A->colptr[j+1]; i++)
      if (A->rowind[i]==j) A->values.d[i] = -100.0;
  for (k=0; k<20; k++) {
    rc = solve(A,Y,B,nps[k%5],&secs);
    if (rc == TAUCS_SUCCESS) {
      printf("FAILED: INDEFINITE nproc=%d, the matrix was factored without an error\n",nps[k%5]);
      failures++;
    }
  }
  printf("INDEFINITE: 20 runs done\n");

  if (failures) {
    printf("test failed (%d failures)\n",failures);
    return 1;
  }
  printf("test succeeded\n");
  return 0;
}
