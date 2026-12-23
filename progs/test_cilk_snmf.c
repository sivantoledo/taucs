/*********************************************************/
/* TAUCS                                                 */
/* Author: Sivan Toledo                                  */
/*********************************************************/
/* 

TAUCS_CONFIG_BEGIN
TAUCS_CONFIG_DEFAULT OFF
TAUCS_CONFIG BASE
TAUCS_CONFIG CILK
TAUCS_CONFIG DREAL
TAUCS_CONFIG LLT
TAUCS_CONFIG METIS
TAUCS_CONFIG MALLOC_STUBS
TAUCS_CONFIG MATRIX_GENERATORS
TAUCS_CONFIG AD_HOC_TEST
TAUCS_CONFIG_END

*/

#include <stdio.h>
#include "taucs.h"

#ifdef TAUCS_BLAS_UNDERSCORE
#define my_dnrm2 dnrm2_
#else
#define my_dnrm2 dnrm2
#endif

double my_dnrm2();

int main()
{
  int xyz = 30;
  int i;
  int* perm;
  int* invperm;
  
  taucs_ccs_matrix*  A;
  taucs_ccs_matrix*  PAPT;
  void*              L;

  double*      Xd;
  double*      Bd;
  double*      PXd;
  double*      PBd;
  double*      NXd;

  taucs_logfile("stdout");

  A = taucs_ccs_generate_mesh3d(xyz,xyz,xyz);
  if (!A) {
    taucs_printf("Matrix generation failed\n");
    return 1;
  }

  Xd =(double*)malloc((A->n)*sizeof(double));
  /* Claude fix Dec 2026: the other vectors were never allocated */
  Bd =(double*)malloc((A->n)*sizeof(double));
  PXd=(double*)malloc((A->n)*sizeof(double));
  PBd=(double*)malloc((A->n)*sizeof(double));
  NXd=(double*)malloc((A->n)*sizeof(double));
  if (!Xd || !Bd || !PXd || !PBd || !NXd) {
    taucs_printf("Vector allocation failed\n");
    return 1;
  }
  for(i=0; i<A->n; i++) (Xd)[i]=(float)((double)random()/RAND_MAX);
  taucs_ccs_times_vec(A,Xd,Bd);

  taucs_ccs_order(A,&perm,&invperm,"metis");
  if (!perm) {
    taucs_printf("Ordering failed\n");
    return 1;
  }

  PAPT = taucs_ccs_permute_symmetrically(A,perm,invperm);
  if (!PAPT) {
    taucs_printf("Permute rows and columns failed\n");
    return 1;
  }

  L = taucs_ccs_factor_llt_mf(PAPT);
  if (!L) {
    taucs_printf("Factorization failed\n");
    return 1;
  }

  taucs_vec_permute(A->n,A->flags,Bd,PBd,perm);
  /* Claude fix Dec 2026: the solution NXd comes first, the rhs PBd second */
  taucs_supernodal_solve_llt(L,NXd,PBd); /* direct solver */
  /* Claude fix Dec 2026: the solution NXd is the input, PXd the output */
  taucs_vec_ipermute(A->n,A->flags,NXd,PXd,perm);

  {
    int one = 1;
    int i;
    double relerr;

    /* Claude fix Dec 2026: compare the unpermuted solution PXd with Xd */
    for(i=0; i<A->n; i++) NXd[i] = PXd[i]-Xd[i];
    relerr = my_dnrm2(&(A->n),NXd,&one)/my_dnrm2(&(A->n),Xd,&one);
    taucs_printf("2-norm relative error %.2e \n",relerr);
    /* Claude fix Dec 2026: fail if the error is too high, as test_linsolve does */
    if (relerr > 1e-8) {
      taucs_printf("test failed, error seems too high\n");
      return 1;
    }
  }

  taucs_printf("test succeeded\n");
  return 0;
}
