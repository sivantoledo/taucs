/*********************************************************/
/* TAUCS                                                 */
/* Author: Sivan Toledo                                  */
/*********************************************************/

/*#pragma lang +C*/

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <limits.h>
#include <string.h>
#include <math.h>

#include "taucs.h"

#ifdef OSTYPE_win32
#include <io.h> /*_telli64, _lseeki64*/
#else
#include <unistd.h>
#endif

#include <sys/types.h>
#include <sys/stat.h>

/*********************************************************/
/* input validation helpers                              */
/*********************************************************/

/*
  Fixed by Claude, December 2026.
  Checks that a 0-based compressed-column structure that came from a
  file is consistent, so that the rest of TAUCS can index with it
  safely: colptr starts at 0, never decreases and ends at nnz, and
  every row index is in [0,nrows). If flags mark the matrix as
  symmetric/hermitian with only the lower (or upper) triangle stored,
  the matrix must be square and every entry must be in that triangle.
  Pass rowind == NULL to check only colptr (before rowind is read).
  Returns 1 if the structure is valid; otherwise prints a message
  and returns 0.
*/
static int
taucs_ccs_io_valid_structure(const char* who,
                             int nrows, int ncols, int nnz,
                             const int* colptr, const int* rowind,
                             int flags)
{
  int j, ip, i;
  int triangle = 0; /* 0: any, 1: lower, 2: upper */

  if (flags & (TAUCS_SYMMETRIC | TAUCS_HERMITIAN)) {
    if (flags & TAUCS_LOWER) triangle = 1;
    else if (flags & TAUCS_UPPER) triangle = 2;
  }

  if (nrows < 0 || ncols < 0 || nnz < 0) {
    taucs_printf("%s: invalid dimensions (%d rows, %d columns, %d nonzeros)\n",
                 who, nrows, ncols, nnz);
    return 0;
  }
  if (triangle && nrows != ncols) {
    taucs_printf("%s: symmetric/hermitian matrix is not square (%d by %d)\n",
                 who, nrows, ncols);
    return 0;
  }
  if (colptr[0] != 0) {
    taucs_printf("%s: first column pointer is %d, expected 0\n",
                 who, colptr[0]);
    return 0;
  }
  for (j=0; j<ncols; j++) {
    if (colptr[j+1] < colptr[j]) {
      taucs_printf("%s: column pointers decrease at column %d\n", who, j);
      return 0;
    }
  }
  if (colptr[ncols] != nnz) {
    taucs_printf("%s: last column pointer is %d, expected %d\n",
                 who, colptr[ncols], nnz);
    return 0;
  }
  if (rowind == NULL) return 1;

  for (j=0; j<ncols; j++) {
    for (ip=colptr[j]; ip<colptr[j+1]; ip++) {
      i = rowind[ip];
      if (i < 0 || i >= nrows) {
        taucs_printf("%s: row index %d out of range in column %d\n",
                     who, i, j);
        return 0;
      }
      if ((triangle == 1 && i < j) || (triangle == 2 && i > j)) {
        taucs_printf("%s: entry (%d,%d) is outside the stored triangle\n",
                     who, i, j);
        return 0;
      }
    }
  }
  return 1;
}

#ifdef TAUCS_CORE_GENERAL
/*
  Fixed by Claude, December 2026.
  Reads exactly 'bytes' bytes, retrying after partial reads.
  Returns 1 on success, 0 on error or premature end of file, so that
  callers never go on with uninitialized data from a truncated file.
*/
static int
taucs_ccs_io_read_exact(int f, void* buf, size_t bytes)
{
  char*   p = (char*) buf;
  ssize_t r;

  while (bytes > 0) {
    r = read(f, p, bytes);
    if (r <= 0) return 0;
    p     += r;
    bytes -= (size_t) r;
  }
  return 1;
}
#endif /* TAUCS_CORE_GENERAL */
#include <fcntl.h>


/*********************************************************/
/* read binary                                           */
/*********************************************************/

#ifdef TAUCS_CORE_GENERAL

taucs_ccs_matrix* 
taucs_ccs_read_binary(char* filename)
{
  taucs_ccs_matrix* A = NULL; /* warning*/
  int  nrows,ncols,flags,j,nnz;/*omer*/
  int     f;
  int     ok = 0;
  int*    colptr;

  taucs_printf("taucs_ccs_binary: reading binary matrix %s\n",filename);
  
#ifdef OSTYPE_win32
  f = open(filename,_O_RDONLY |_O_BINARY);
#else
  f = open(filename,O_RDONLY);
#endif
  /*f = open(filename,O_RDONLY);*/

  /* Fixed by Claude, December 2026: check that the file was opened. */
  if (f < 0) {
    taucs_printf("taucs_ccs_read_binary: could not open %s\n",filename);
    return NULL;
  }

  /* Fixed by Claude, December 2026: check that the header was read in
     full and that the dimensions are sane before allocating with them. */
  if (!taucs_ccs_io_read_exact(f,&nrows,sizeof(int))
      || !taucs_ccs_io_read_exact(f,&ncols,sizeof(int))
      || !taucs_ccs_io_read_exact(f,&flags,sizeof(int))) {
    taucs_printf("taucs_ccs_read_binary: truncated header in %s\n",filename);
    close(f);
    return NULL;
  }

  taucs_printf("\t%d-by-%d, flags = %08x\n",nrows,ncols,flags);
  taucs_printf("\t%d-by-%d, flags = %d  \n",nrows,ncols,flags);

  if (nrows < 0 || ncols < 0 || ncols >= INT_MAX) {
    taucs_printf("taucs_ccs_read_binary: invalid dimensions %d-by-%d\n",
                 nrows,ncols);
    close(f);
    return NULL;
  }

  /* Fixed by Claude, December 2026: handle allocation failure and a
     truncated column-pointer array instead of asserting/ignoring it. */
  colptr = (int*) taucs_malloc(((size_t) ncols+1) * sizeof(int));
  if (!colptr) {
    taucs_printf("taucs_ccs_read_binary: out of memory\n");
    close(f);
    return NULL;
  }
  
  if (!taucs_ccs_io_read_exact(f,colptr,((size_t) ncols+1)*sizeof(int))) {
    taucs_printf("taucs_ccs_read_binary: truncated column pointers\n");
    taucs_free(colptr);
    close(f);
    return NULL;
  }

  taucs_printf("colptr = [");
  for(j=0; j<min(ncols-1,10); j++)
    taucs_printf("%d,",colptr[j]);
  taucs_printf("...,%d]\n",colptr[ncols]);

  /* Fixed by Claude, December 2026: validate the column pointers before
     colptr[ncols] is used as the number of nonzeros to allocate and read. */
  nnz = colptr[ncols];
  if (!taucs_ccs_io_valid_structure("taucs_ccs_read_binary",
                                    nrows,ncols,nnz,colptr,NULL,0)) {
    taucs_free(colptr);
    close(f);
    return NULL;
  }

  /* Fixed by Claude, December 2026: check every read below (ok), and
     free/close on all failure paths. */
	if ( 0 ) /* we need this so that we have 'else if' in each type */
	{}
#ifdef TAUCS_DOUBLE_IN_BUILD
  else if (flags & TAUCS_DOUBLE) {
    A = taucs_dccs_create(nrows,ncols,nnz);
    if (A)
      ok = taucs_ccs_io_read_exact(f,A->rowind,(size_t)nnz*sizeof(int))
        && taucs_ccs_io_read_exact(f,A->values.d,(size_t)nnz*sizeof(taucs_double));
  }
#endif

#ifdef TAUCS_SINGLE_IN_BUILD
  else if (flags & TAUCS_SINGLE) {
    A = taucs_sccs_create(nrows,ncols,nnz);
    if (A)
      ok = taucs_ccs_io_read_exact(f,A->rowind,(size_t)nnz*sizeof(int))
        && taucs_ccs_io_read_exact(f,A->values.s,(size_t)nnz*sizeof(taucs_single));
  }
#endif

#ifdef TAUCS_DCOMPLEX_IN_BUILD
  else if (flags & TAUCS_DCOMPLEX) {
    A = taucs_zccs_create(nrows,ncols,nnz);
    if (A)
      ok = taucs_ccs_io_read_exact(f,A->rowind,(size_t)nnz*sizeof(int))
        && taucs_ccs_io_read_exact(f,A->values.z,(size_t)nnz*sizeof(taucs_dcomplex));
  }
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
  else if (flags & TAUCS_SCOMPLEX) {
    A = taucs_cccs_create(nrows,ncols,nnz);
    if (A)
      ok = taucs_ccs_io_read_exact(f,A->rowind,(size_t)nnz*sizeof(int))
        && taucs_ccs_io_read_exact(f,A->values.c,(size_t)nnz*sizeof(taucs_scomplex));
  }
#endif
	else {
    /* Fixed by Claude, December 2026: the data type comes from the file,
       so an unknown type is an input error, not an assertion. */
    taucs_printf("taucs_ccs_read_binary: unsupported data type in flags %08x\n",
                 flags);
  }

  close(f);

  if (!A) {
    taucs_free(colptr);
    return NULL;
  }

  A->flags = flags;
  
  for (j=0; j<=ncols; j++) (A->colptr)[j] = colptr[j];

  taucs_free(colptr);

  /* Fixed by Claude, December 2026: reject truncated files and row
     indices that are out of range or outside the stored triangle. */
  if (!ok) {
    taucs_printf("taucs_ccs_read_binary: truncated file %s\n",filename);
    taucs_ccs_free(A);
    return NULL;
  }
  if (!taucs_ccs_io_valid_structure("taucs_ccs_read_binary",
                                    nrows,ncols,nnz,A->colptr,A->rowind,flags)) {
    taucs_ccs_free(A);
    return NULL;
  }

  taucs_printf("taucs_ccs_read_binary: done reading\n");

  return A;
}

/*********************************************************/
/* read hb                                               */
/*********************************************************/


taucs_ccs_matrix* 
taucs_ccs_read_hb(char* filename,int flags)
{
  taucs_ccs_matrix* A = NULL;
  int  nrows,ncols,nnz,j;
  char fname[256];
  char type[3];
  
  /* Fixed by Claude, December 2026: the name is copied into a fixed
     256-byte buffer for the Fortran reader; refuse longer names instead
     of overflowing the buffer. */
  if (strlen(filename) >= sizeof(fname)) {
    taucs_printf("taucs_ccs_read_hb: file name too long: %s\n",filename);
    return NULL;
  }
  for (j=0; j<256; j++) fname[j] = ' ';
  strcpy(fname,filename);

  taucs_printf("taucs_ccs_read_hb: reading HB matrix %s\n",filename);

  ireadhb_(fname,type,&nrows,&ncols,&nnz);

  /* Fixed by Claude, December 2026: the dimensions come from the file
     header; reject values that cannot describe a matrix before they are
     used to allocate the arrays the Fortran reader fills. */
  if (nrows < 0 || ncols < 0 || nnz < 0 || ncols >= INT_MAX) {
    taucs_printf("taucs_ccs_read_hb: invalid header (%d rows, %d columns, %d nonzeros)\n",
                 nrows,ncols,nnz);
    return NULL;
  }

  if (type[0] == 'p' || type[0] == 'P') {

		if ( 0 ); /* we need this so that we have 'else if' in each type */
#ifdef TAUCS_DOUBLE_IN_BUILD
		else if (flags & TAUCS_DOUBLE) {
      A = taucs_dccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      dreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.d/*taucs_values*/);
    }
#endif

#ifdef TAUCS_SINGLE_IN_BUILD
		else if (flags & TAUCS_SINGLE) {
      A = taucs_sccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      sreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.s/*taucs_values*/);
    }
#endif

#ifdef TAUCS_DCOMPLEX_IN_BUILD
		else if (flags & TAUCS_DCOMPLEX) {
      A = taucs_zccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      zreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.z/*taucs_values*/);
    }
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
		else if (flags & TAUCS_SCOMPLEX) {
      A = taucs_cccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      creadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.c/*taucs_values*/);
    }
#endif
    else {
      /* Fixed by Claude, December 2026: the matrix type comes from the
         file, so a type this build cannot hold is an input error, not an
         assertion; A stays NULL and is handled below. */
      taucs_printf("taucs_ccs_read_hb: matrix type %c%c%c does not match the requested data type\n",
                   type[0],type[1],type[2]);
    }
  }

  if (type[0] == 'r' || type[0] == 'R') {
		if ( 0 ); /* we need this so that we have 'else if' in each type */
#ifdef TAUCS_DOUBLE_IN_BUILD
		else if (flags & TAUCS_DOUBLE) {
      A = taucs_dccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      dreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.d/*taucs_values*/);
    }
#endif

#ifdef TAUCS_SINGLE_IN_BUILD
		else if (flags & TAUCS_SINGLE) {
      A = taucs_sccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      sreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.s/*taucs_values*/);
    }
#endif

#ifdef TAUCS_DCOMPLEX_IN_BUILD
		else if (flags & TAUCS_DCOMPLEX) {
      taucs_printf("taucs_ccs_read_hb: warning: requested a complex type, matrix is real\n");
      A = taucs_dccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      dreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.d/*taucs_values*/);
    }
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
		else if (flags & TAUCS_SCOMPLEX) {
      taucs_printf("taucs_ccs_read_hb: warning: requested a complex type, matrix is real\n");
      A = taucs_sccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      sreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.s/*taucs_values*/);
    }
#endif
    else {
      /* Fixed by Claude, December 2026: the matrix type comes from the
         file, so a type this build cannot hold is an input error, not an
         assertion; A stays NULL and is handled below. */
      taucs_printf("taucs_ccs_read_hb: matrix type %c%c%c does not match the requested data type\n",
                   type[0],type[1],type[2]);
    }
  }

  if (type[0] == 'c' || type[0] == 'C') {
		if ( 0 ); /* we need this so that we have 'else if' in each type */
#ifdef TAUCS_DCOMPLEX_IN_BUILD
		else if (flags & TAUCS_DCOMPLEX) {
      A = taucs_zccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      zreadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.z/*taucs_values*/);
    }
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
		else if (flags & TAUCS_SCOMPLEX) {
      taucs_printf("taucs_ccs_read_hb: warning: requested a complex type, matrix is real\n");
      A = taucs_cccs_create(nrows,ncols,nnz);
      if (!A) return NULL;
      creadhb_(fname,&nrows,&ncols,&nnz,
	       /*A->colptr,A->rowind,A->values); omer*/
				 A->colptr,A->rowind,A->values.c/*taucs_values*/);
    }
#endif
    else {
      /* Fixed by Claude, December 2026: the matrix type comes from the
         file, so a type this build cannot hold is an input error, not an
         assertion; A stays NULL and is handled below. */
      taucs_printf("taucs_ccs_read_hb: matrix type %c%c%c does not match the requested data type\n",
                   type[0],type[1],type[2]);
    }
  }

  /* Fixed by Claude, December 2026: an unknown type letter in the file,
     or a type mismatch above, used to leave A NULL and crash below. */
  if (!A) {
    taucs_printf("taucs_ccs_read_hb: could not read %s\n",filename);
    return NULL;
  }

  if (type[1] == 's' || type[1] == 'S')
    A->flags |= TAUCS_SYMMETRIC | TAUCS_LOWER;
  if (type[1] == 'h' || type[1] == 'H')
    A->flags |= TAUCS_HERMITIAN | TAUCS_LOWER;

  /* make indices 0-based */
  for (j=0; j<=ncols; j++) ((A->colptr)[j])--;
  for (j=0; j<nnz;    j++) ((A->rowind)[j])--;

  /* Fixed by Claude, December 2026: check the pointers and row indices
     read from the file before anyone indexes with them. */
  if (!taucs_ccs_io_valid_structure("taucs_ccs_read_hb",
                                    nrows,ncols,nnz,A->colptr,A->rowind,
                                    A->flags)) {
    taucs_ccs_free(A);
    return NULL;
  }

  taucs_printf("taucs_ccs_read_hb: done reading\n");

  return A;
}


/*********************************************************/
/* write ijv                                             */
/*********************************************************/


int
taucs_ccs_write_ijv(taucs_ccs_matrix* m, char* ijvfilename)
{

#ifdef TAUCS_DOUBLE_IN_BUILD
  if (m->flags & TAUCS_DOUBLE)
    return taucs_dccs_write_ijv(m,ijvfilename);
#endif

#ifdef TAUCS_SINGLE_IN_BUILD
  if (m->flags & TAUCS_SINGLE)
    return taucs_sccs_write_ijv(m,ijvfilename);
#endif

#ifdef TAUCS_DCOMPLEX_IN_BUILD
  if (m->flags & TAUCS_DCOMPLEX)
    return taucs_zccs_write_ijv(m,ijvfilename);
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
  if (m->flags & TAUCS_SCOMPLEX)
    return taucs_cccs_write_ijv(m,ijvfilename);
#endif
  
  assert(0);
  /*added omer*/
  return -1;
}

#endif /* TAUCS_CORE_GENERAL */


#ifndef TAUCS_CORE_GENERAL
int
taucs_dtl(ccs_write_ijv)(taucs_ccs_matrix* m, 
			 char* ijvfilename)
{
  int i,ip,j,n;
  taucs_datatype Aij;
  FILE* f;

  f = fopen(ijvfilename , "w");

  if (f == NULL) {
    taucs_printf("taucs_ccs_write_ijv: could not open ijv file %s\n",ijvfilename);
    return -1;
  }

  n = m->n;
  
  for (j=0; j<n; j++) {
    for (ip = (m->colptr)[j]; ip < (m->colptr[j+1]); ip++) {
      i   = (m->rowind)[ip];
      Aij = (m->taucs_values)[ip];

#ifdef TAUCS_CORE_DOUBLE
      fprintf(f,"%d %d %0.17e\n",i+1,j+1,Aij);
      if (i != j && ((m->flags) & TAUCS_SYMMETRIC))
	fprintf(f,"%d %d %0.17e\n",j+1,i+1,Aij);
#endif

#ifdef TAUCS_CORE_SINGLE
      fprintf(f,"%d %d %0.9e\n",i+1,j+1,Aij);
      if (i != j && ((m->flags) & TAUCS_SYMMETRIC))
	fprintf(f,"%d %d %0.9e\n",j+1,i+1,Aij);
#endif
      
#ifdef TAUCS_CORE_DCOMPLEX
      fprintf(f,"%d %d %0.17e+%0.17ei\n",i+1,j+1,taucs_re(Aij),taucs_im(Aij));
      if (i != j && ((m->flags) & TAUCS_SYMMETRIC))
	fprintf(f,"%d %d %0.17e+%0.17ei\n",j+1,i+1,taucs_re(Aij),taucs_re(Aij));
#endif
      
#ifdef TAUCS_CORE_SCOMPLEX
      fprintf(f,"%d %d %0.9e+%0.9ei\n",i+1,j+1,taucs_re(Aij),taucs_im(Aij));
      if (i != j && ((m->flags) & TAUCS_SYMMETRIC))
	fprintf(f,"%d %d %0.9e+%0.9ei\n",j+1,i+1,taucs_re(Aij),taucs_im(Aij));
#endif      

    }
  }

  fclose(f);

  return 0;
} 

#endif /*#ifndef TAUCS_CORE_GENERAL*/

/*********************************************************/
/* read ijv                                              */
/*********************************************************/

#ifdef TAUCS_CORE_GENERAL

taucs_ccs_matrix* 
taucs_ccs_read_ijv(char* ijvfilename,int flags)
{

#ifdef TAUCS_DOUBLE_IN_BUILD
  if (flags & TAUCS_DOUBLE)
    return taucs_dccs_read_ijv(ijvfilename,flags);
#endif

#ifdef TAUCS_SINGLE_IN_BUILD
  if (flags & TAUCS_SINGLE)
    return taucs_sccs_read_ijv(ijvfilename,flags);
#endif

#ifdef TAUCS_DCOMPLEX_IN_BUILD
  if (flags & TAUCS_DCOMPLEX)
    return taucs_zccs_read_ijv(ijvfilename,flags);
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
  if (flags & TAUCS_SCOMPLEX)
    return taucs_cccs_read_ijv(ijvfilename,flags);
#endif
  
  assert(0);
  /*added omer*/
  return NULL;
}

#endif /* TAUCS_CORE_GENERAL */

#ifndef TAUCS_CORE_GENERAL

taucs_ccs_matrix* 
taucs_dtl(ccs_read_ijv)(char* ijvfilename,int flags)
{
  FILE* f;
  taucs_ccs_matrix*  m;
  int*    clen; 
  int*    is; 
  int*    js;
  taucs_datatype* vs;
  int ncols, nrows, nnz;
  int i,j,k,n;
  double         di,dj;
  taucs_datatype dv;

  f = fopen (ijvfilename , "r");

  if (f == NULL) {
    taucs_printf("taucs_ccs_read_ijv: could not open ijv file %s\n",ijvfilename);
    return NULL;
  }

  n = 10000;
  is = (int*)    taucs_malloc(n*sizeof(int));
  js = (int*)    taucs_malloc(n*sizeof(int));
  vs = (taucs_datatype*) taucs_malloc(n*sizeof(taucs_datatype));
  if (!is || !js || !vs) {
    taucs_printf("symccs_read_ijv: out of memory\n");
    taucs_free(is); taucs_free(js); taucs_free(vs); 
    return NULL; 
  }

  nnz = 0;
  nrows = ncols = 0;
  while (!feof(f)) {
    if (nnz == n) {
      n = (int) ( 1.25 * (double) n);
      taucs_printf("taucs_ccs_read_ijv: allocating %d ijv's\n",n);
      is = (int*)    taucs_realloc(is,n*sizeof(int));
      js = (int*)    taucs_realloc(js,n*sizeof(int));
      vs = (taucs_datatype*) taucs_realloc(vs,n*sizeof(taucs_datatype));
      if (!is || !js || !vs) { 
	taucs_printf("taucs_ccs_read_ijv: out of memory\n");
	taucs_free(is); taucs_free(js); taucs_free(vs); 
	return NULL; 
      }
    }

#ifdef TAUCS_CORE_DOUBLE
    if (fscanf(f, "%lg %lg %lg", &di, &dj, &dv) != 3) break;
#endif

#ifdef TAUCS_CORE_SINGLE
    if (fscanf(f, "%lg %lg %g", &di, &dj, &dv) != 3) break;
#endif

#ifdef TAUCS_CORE_COMPLEX
    {
      taucs_real_datatype dv_i;
      taucs_real_datatype dv_r;

#ifdef TAUCS_CORE_DCOMPLEX
      if (fscanf(f, "%lg %lg %lg+%lgi", &di, &dj, &dv_r,&dv_i) != 4) break;
#endif
#ifdef TAUCS_CORE_SCOMPLEX
      if (fscanf(f, "%lg %lg %g+%gi", &di, &dj, &dv_r, &dv_i) != 4) break;
#endif
      dv = taucs_complex_create(dv_r,dv_i);
    }
#endif

    /*
      The following check is by Claude based on a vulnerability report from
      Deus Rex
    */
    /* Indices are 1-based. Reject anything that is not in [1, INT_MAX-1]
       before converting to int: a zero/negative index would be used as a
       negative array subscript below, and converting a huge value or NaN
       to int is undefined behavior. NaN fails both comparisons. */
    if (!(di >= 1.0 && di < (double) INT_MAX &&
          dj >= 1.0 && dj < (double) INT_MAX)) {
      taucs_printf("taucs_ccs_read: entry %d has an invalid index (%g,%g)\n",
                   nnz+1, di, dj);
      fclose(f);
      taucs_free(is); taucs_free(js); taucs_free(vs);
      return NULL;
    }
    is[nnz] = (int)di; js[nnz] = (int)dj; vs[nnz] = dv;/*omer*/
    /* we read the lower part */
    if ((flags & TAUCS_SYMMETRIC) && is[nnz] < js[nnz]) continue; 
    if ((flags & TAUCS_HERMITIAN) && is[nnz] < js[nnz]) continue; 
    nrows = max(is[nnz],nrows);
    ncols = max(js[nnz],ncols);
    nnz++;
   }

  fclose ( f );

  m = (taucs_ccs_matrix*) taucs_malloc(sizeof(taucs_ccs_matrix));
  if (!m) { 
    taucs_printf("taucs_ccs_read_ijv: out of memory\n");
    taucs_free(is); taucs_free(js); taucs_free(vs); 
    return NULL; 
  }
  m->n      = nrows;
  m->m      = ncols;
  m->flags  = 0;
  if (flags & TAUCS_SYMMETRIC) 
    m->flags  = TAUCS_SYMMETRIC | TAUCS_LOWER;
  if (flags & TAUCS_HERMITIAN) 
    m->flags  = TAUCS_HERMITIAN | TAUCS_LOWER;

#ifdef TAUCS_CORE_DOUBLE
  m->flags |= TAUCS_DOUBLE;
#endif

#ifdef TAUCS_CORE_SINGLE
  m->flags |= TAUCS_SINGLE;
#endif

#ifdef TAUCS_CORE_DCOMPLEX
  m->flags |= TAUCS_DCOMPLEX;
#endif

#ifdef TAUCS_CORE_SCOMPLEX
  m->flags |= TAUCS_SCOMPLEX;
#endif

  clen      = (int*)    taucs_malloc((ncols+1) * sizeof(int));
  m->colptr = (int*)    taucs_malloc((ncols+1) * sizeof(int));
  m->rowind = (int*)    taucs_malloc(nnz       * sizeof(int));
  m->taucs_values = (taucs_datatype*) taucs_malloc(nnz * sizeof(taucs_datatype));
  if (!clen || !(m->colptr) || !(m->rowind) || !(m->taucs_values)) {
    taucs_printf("taucs_ccs_read_ijv: out of memory: ncols=%d nnz=%d\n",ncols,nnz);
    taucs_free(clen); taucs_free(m->colptr); taucs_free(m->rowind); 
    taucs_free(m->taucs_values);
    taucs_free (m); taucs_free(is); taucs_free(js); taucs_free(vs); 
    return NULL; 
  }

  for (j=0; j<ncols; j++) clen[j] = 0;
  for (k=0; k<nnz; k++) {
    i = is[k] - 1; /* make it 1-based */
    j = js[k] - 1; /* make it 1-based */
    ( clen[j] )++;
  }
  /* just check */
  k = 0;
  for (j=0; j<ncols; j++) 
    k += clen[j];
  assert(k == nnz);

  /* now compute column pointers */
  
  k = 0;
  for (j=0; j<ncols; j++) {
    int tmp;
    tmp =  clen[j];
    clen[j] = (m->colptr[j]) = k;
    k += tmp;
  }
  clen[ncols] = (m->colptr[ncols]) = k;
  assert(clen[ncols] == nnz);
  
  /* now read matrix into data structure */

  for (k=0; k<nnz; k++) {
    i = is[k] - 1; /* make it 1-based */
    j = js[k] - 1; /* make it 1-based */
    assert(i < nrows);
    assert(j < ncols);
    (m->taucs_values)[ clen[j] ] = vs[k];
    (m->rowind)[ clen[j] ] = i;
    clen[j] ++;
  }
  
  taucs_free(clen);
  taucs_free(vs);
  taucs_free(js);
  taucs_free(is);
  
  taucs_printf("taucs_ccs_read_ijv: read %s, n=%d\n",ijvfilename,m->n);

  return m;
} 

#endif /*#ifndef TAUCS_CORE_GENERAL*/

/*********************************************************/
/* read mtx                                              */
/*********************************************************/

#ifdef TAUCS_CORE_GENERAL

taucs_ccs_matrix* 
taucs_ccs_read_mtx(char* mtxfilename,int flags)
{

#ifdef TAUCS_DOUBLE_IN_BUILD
  if (flags & TAUCS_DOUBLE)
    return taucs_dccs_read_mtx(mtxfilename,flags);
#endif

#ifdef TAUCS_SINGLE_IN_BUILD
  if (flags & TAUCS_SINGLE)
    return taucs_sccs_read_mtx(mtxfilename,flags);
#endif

#ifdef TAUCS_DCOMPLEX_IN_BUILD
  if (flags & TAUCS_DCOMPLEX)
    return taucs_zccs_read_mtx(mtxfilename,flags);
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
  if (flags & TAUCS_SCOMPLEX)
    return taucs_cccs_read_mtx(mtxfilename,flags);
#endif  
	
  assert(0);
  /*added omer*/
  return NULL;
}

#endif /* TAUCS_CORE_GENERAL */

#ifndef TAUCS_CORE_GENERAL

taucs_ccs_matrix* 
taucs_dtl(ccs_read_mtx)(char* filename,int flags)
{
  FILE* f;
  taucs_ccs_matrix*  m;
  int*    clen; 
  int*    is; 
  int*    js;
  taucs_datatype* vs;
  int ncols, nrows, nnz;
  int i,j,k,n;
  double di,dj;
  taucs_datatype dv;

  f = fopen (filename , "r");

  if (f == NULL) {
    taucs_printf("taucs_ccs_read_mtx: could not open mtx file %s\n",filename);
    return NULL;
  }

  if (fscanf(f, "%d %d %d", &nrows, &ncols, &nnz) != 3) {
    taucs_printf("taucs_ccs_read_mtx: wrong header\n");
    fclose(f); /* Fixed by Claude, December 2026: file was left open. */
    return NULL;
  }

  n = 10000;
  is = (int*)    taucs_malloc(n*sizeof(int));
  js = (int*)    taucs_malloc(n*sizeof(int));
  vs = (taucs_datatype*) taucs_malloc(n*sizeof(taucs_datatype));
  if (!is || !js || !vs) {
    taucs_printf("taucs_ccs_read_mtx: out of memory\n");
    taucs_free(is); taucs_free(js); taucs_free(vs); 
    return NULL; 
  }

  nnz = 0;
  nrows = ncols = 0;
  while (!feof(f)) {
    if (nnz == n) {
      n = (int) ( 1.25 * (double) n);
      taucs_printf("taucs_ccs_read_mtx: allocating %d ijv's\n",n);
      is = (int*)    taucs_realloc(is,n*sizeof(int));
      js = (int*)    taucs_realloc(js,n*sizeof(int));
      vs = (taucs_datatype*) taucs_realloc(vs,n*sizeof(taucs_datatype));
      if (!is || !js || !vs) { 
	taucs_printf("taucs_ccs_read_mtx: out of memory\n");
	taucs_free(is); taucs_free(js); taucs_free(vs); 
	return NULL; 
      }
    }

#ifdef TAUCS_CORE_DOUBLE
    if (fscanf(f, "%lg %lg %lg", &di, &dj, &dv) != 3) break;
#endif

#ifdef TAUCS_CORE_SINGLE
    if (fscanf(f, "%lg %lg %g", &di, &dj, &dv) != 3) break;
#endif

#ifdef TAUCS_CORE_COMPLEX
    {
      taucs_real_datatype dv_i;
      taucs_real_datatype dv_r;
#ifdef TAUCS_CORE_DCOMPLEX
      if (fscanf(f, "%lg %lg %lg+%lgi", &di, &dj, &dv_r,&dv_i) != 4) break;
#endif
#ifdef TAUCS_CORE_SCOMPLEX
      if (fscanf(f, "%lg %lg %g+%gi", &di, &dj, &dv_r,&dv_i) != 4) break;
#endif
      dv = taucs_complex_create(dv_r,dv_i);
    }
#endif

    /* Fixed by Claude, December 2026 (vulnerability reported by Deus Rex). */
    /* Indices are 1-based. Reject anything that is not in [1, INT_MAX-1]
       before converting to int: a zero/negative index would be used as a
       negative array subscript below, and converting a huge value or NaN
       to int is undefined behavior. NaN fails both comparisons. */
    if (!(di >= 1.0 && di < (double) INT_MAX &&
          dj >= 1.0 && dj < (double) INT_MAX)) {
      taucs_printf("taucs_ccs_read: entry %d has an invalid index (%g,%g)\n",
                   nnz+1, di, dj);
      fclose(f);
      taucs_free(is); taucs_free(js); taucs_free(vs);
      return NULL;
    }
    is[nnz] = (int)di; js[nnz] = (int)dj; vs[nnz] = dv;/*omer*/
    /* upper or lower might be stored, we use lower */
    if ((flags & TAUCS_SYMMETRIC) && is[nnz] < js[nnz]) {
      int t = is[nnz];
      is[nnz] = js[nnz];
      js[nnz] = t;
    }

    if (flags & TAUCS_PATTERN) {
#ifdef TAUCS_CORE_DOUBLE
      if (is[nnz] == js[nnz]) vs[nnz] = (double) (nrows+1);
      else                    vs[nnz] = -1.0;
#endif

#ifdef TAUCS_CORE_SINGLE
      if (is[nnz] == js[nnz]) vs[nnz] = (float) (nrows+1);
      else                    vs[nnz] = -1.0;
#endif

#ifdef TAUCS_CORE_DCOMPEX
      assert(0);
#endif

#ifdef TAUCS_CORE_SCOMPLEX
      assert(0);
#endif
    }
    nrows = max(is[nnz],nrows);
    ncols = max(js[nnz],ncols);
    nnz++;
   }

  fclose ( f );

  m = (taucs_ccs_matrix*) taucs_malloc(sizeof(taucs_ccs_matrix));
  if (!m) { 
    taucs_printf("taucs_ccs_read_mtx: out of memory\n");
    taucs_free(is); taucs_free(js); taucs_free(vs); 
    return NULL; 
  }
  m->n      = nrows;
  m->m      = ncols;
  if (flags & TAUCS_SYMMETRIC) 
    m->flags  = TAUCS_SYMMETRIC | TAUCS_LOWER;
  else
    m->flags  = 0;

#ifdef TAUCS_CORE_DOUBLE
  m->flags |= TAUCS_DOUBLE;
#endif

#ifdef TAUCS_CORE_SINGLE
  m->flags |= TAUCS_SINGLE;
#endif

#ifdef TAUCS_CORE_DCOMPLEX
  m->flags |= TAUCS_DCOMPLEX;
#endif

#ifdef TAUCS_CORE_SCOMPLEX
  m->flags |= TAUCS_SCOMPLEX;
#endif

  clen      = (int*)    taucs_malloc((ncols+1) * sizeof(int));
  m->colptr = (int*)    taucs_malloc((ncols+1) * sizeof(int));
  m->rowind = (int*)    taucs_malloc(nnz       * sizeof(int));
  m->taucs_values = (taucs_datatype*) taucs_malloc(nnz * sizeof(taucs_datatype));
  if (!clen || !(m->colptr) || !(m->rowind) || !(m->taucs_values)) {
    taucs_printf("taucs_ccs_read_mtx: out of memory: ncols=%d nnz=%d\n",ncols,nnz);
    taucs_free(clen); taucs_free(m->colptr); taucs_free(m->rowind); 
    taucs_free(m->taucs_values);
    taucs_free (m); taucs_free(is); taucs_free(js); taucs_free(vs); 
    return NULL; 
  }

  for (j=0; j<ncols; j++) clen[j] = 0;
  for (k=0; k<nnz; k++) {
    i = is[k] - 1; /* make it 1-based */
    j = js[k] - 1; /* make it 1-based */
    ( clen[j] )++;
  }
  /* just check */
  k = 0;
  for (j=0; j<ncols; j++) 
    k += clen[j];
  assert(k == nnz);

  /* now compute column pointers */
  
  k = 0;
  for (j=0; j<ncols; j++) {
    int tmp;
    tmp =  clen[j];
    clen[j] = (m->colptr[j]) = k;
    k += tmp;
  }
  clen[ncols] = (m->colptr[ncols]) = k;
  assert(clen[ncols] == nnz);
  
  /* now read matrix into data structure */

  for (k=0; k<nnz; k++) {
    i = is[k] - 1; /* make it 1-based */
    j = js[k] - 1; /* make it 1-based */
    assert(i < nrows);
    assert(j < ncols);
    (m->taucs_values)[ clen[j] ] = vs[k];
    (m->rowind)[ clen[j] ] = i;
    clen[j] ++;
  }
  
  taucs_free(clen);
  taucs_free(vs);
  taucs_free(js);
  taucs_free(is);
  
  taucs_printf("taucs_ccs_read_mtx: read %s, n=%d\n",filename,m->n);

  return m;
} 

#endif /* #ifndef TAUCS_CORE_GENERAL */

/*********************************************************/
/* read ccs                                              */
/*********************************************************/

#ifdef TAUCS_CORE_GENERAL

taucs_ccs_matrix* 
taucs_ccs_read_ccs(char* ccsfilename,int flags)
{

#ifdef TAUCS_DOUBLE_IN_BUILD
  if (flags & TAUCS_DOUBLE)
    return taucs_dccs_read_ccs(ccsfilename,flags);
#endif

#ifdef TAUCS_SINGLE_IN_BUILD
  if (flags & TAUCS_SINGLE)
    return taucs_sccs_read_ccs(ccsfilename,flags);
#endif

#ifdef TAUCS_DCOMPLEX_IN_BUILD
  if (flags & TAUCS_DCOMPLEX)
    return taucs_zccs_read_ccs(ccsfilename,flags);
#endif

#ifdef TAUCS_SCOMPLEX_IN_BUILD
  if (flags & TAUCS_SCOMPLEX)
    return taucs_cccs_read_ccs(ccsfilename,flags);
#endif  
	
  assert(0);
  /*added omer*/
  return NULL;
}

#endif /* TAUCS_CORE_GENERAL */

#ifndef TAUCS_CORE_GENERAL

taucs_ccs_matrix* 
taucs_dtl(ccs_read_ccs)(char* filename,int flags)
{
  FILE* f;
  taucs_ccs_matrix*  m;

  /*
  int*    clen; 
  int*    is; 
  int*    js;
  taucs_datatype* vs;
  int ncols, nrows, nnz;
  int i,ip,j,k,n;
  */
  /* taucs_datatype dv;*/
  /* double         di,dj;*/

  int i,N,nnz,*pointers;
  int ok = 1;

  f = fopen(filename ,"r");

  if (f == NULL) {
    taucs_printf("taucs_ccs_read_ccs: could not open ccs file %s\n",filename);
    return NULL;
  }

  /* Fixed by Claude, December 2026: check every fscanf, the dimension,
     and the allocation; previously a short or malformed file left
     N and the arrays uninitialized, and the file was never closed. */
  if (fscanf(f,"%d",&N) != 1 || N < 0 || N >= INT_MAX) {
    taucs_printf("taucs_ccs_read_ccs: invalid or missing dimension in %s\n",filename);
    fclose(f);
    return NULL;
  }

  pointers = (int*) taucs_malloc(((size_t) N+1)*sizeof(int));
  if (!pointers) {
    taucs_printf("taucs_ccs_read_ccs: out of memory\n");
    fclose(f);
    return NULL;
  }
  for(i=0; i<N+1; ++i) {
    if (fscanf(f,"%d",&pointers[i]) != 1) {
      taucs_printf("taucs_ccs_read_ccs: missing column pointer %d\n",i);
      taucs_free(pointers);
      fclose(f);
      return NULL;
    }
  }

  /* Fixed by Claude, December 2026: validate the column pointers before
     pointers[N] is used as the number of nonzeros to allocate and read. */
  nnz = pointers[N];
  if (!taucs_ccs_io_valid_structure("taucs_ccs_read_ccs",
                                    N,N,nnz,pointers,NULL,0)) {
    taucs_free(pointers);
    fclose(f);
    return NULL;
  }

  m = taucs_dtl(ccs_create)(N, N, nnz);
  if (!m) { /* Fixed by Claude, December 2026: allocation was unchecked. */
    taucs_free(pointers);
    fclose(f);
    return NULL;
  }
  for (i=0; i<=N; i++) (m->colptr)[i] = pointers[i];
  taucs_free(pointers);

  for(i=0; ok && i<nnz; ++i)
    ok = (fscanf(f,"%d",(m->rowind)+i) == 1);

#ifdef TAUCS_CORE_DOUBLE  
  for(i=0; ok && i<nnz; ++i)
    ok = (fscanf(f,"%lg",(m->taucs_values)+i) == 1);
#endif
  
#ifdef TAUCS_CORE_SINGLE  
  for(i=0; ok && i<nnz; ++i)
    ok = (fscanf(f,"%g",(m->taucs_values)+i) == 1);
#endif
  
#ifdef TAUCS_CORE_DCOMPLEX  
  for(i=0; ok && i<nnz; ++i) {
    taucs_real_datatype dv_r;
    taucs_real_datatype dv_i;
    ok = (fscanf(f,"%lg+%lgi",&dv_r,&dv_i) == 2);
    if (ok) (m->taucs_values)[i] = taucs_complex_create(dv_r,dv_i);
  }
#endif
  
#ifdef TAUCS_CORE_SCOMPLEX
  for(i=0; ok && i<nnz; ++i) {
    taucs_real_datatype dv_r;
    taucs_real_datatype dv_i;
    ok = (fscanf(f,"%g+%gi",&dv_r,&dv_i) == 2);
    if (ok) (m->taucs_values)[i] = taucs_complex_create(dv_r,dv_i);
  }
#endif

  fclose(f);

  if (!ok) {
    taucs_printf("taucs_ccs_read_ccs: missing or malformed entry in %s\n",filename);
    taucs_dtl(ccs_free)(m);
    return NULL;
  }
  
  if (flags & TAUCS_SYMMETRIC) {
    m->flags  = TAUCS_SYMMETRIC | TAUCS_LOWER;
  } else
    m->flags  = 0;

  /* Fixed by Claude, December 2026: check that every row index is in
     range (and, for symmetric matrices, in the lower triangle). This
     replaces an assert that did not check the range and that vanished
     under -DNDEBUG. */
  if (!taucs_ccs_io_valid_structure("taucs_ccs_read_ccs",
                                    N,N,nnz,m->colptr,m->rowind,m->flags)) {
    taucs_dtl(ccs_free)(m);
    return NULL;
  }

#ifdef TAUCS_CORE_DOUBLE
  m->flags |= TAUCS_DOUBLE;
#endif

#ifdef TAUCS_CORE_SINGLE
  m->flags |= TAUCS_SINGLE;
#endif

#ifdef TAUCS_CORE_DCOMPLEX
  m->flags |= TAUCS_DCOMPLEX;
#endif

#ifdef TAUCS_CORE_SCOMPLEX
  m->flags |= TAUCS_SCOMPLEX;
#endif

  taucs_printf("taucs_ccs_read_ccs: read %s, n=%d\n",filename,m->n);

  return m;
} 

#endif /*#ifndef TAUCS_CORE_GENERAL*/

/*********************************************************/
/* vector io                                             */
/*********************************************************/

#ifdef TAUCS_CORE_GENERAL

void* 
taucs_vec_read_binary(int n, int flags, char* filename)
{
  void*  v = NULL; /* warning */
  /*int   nrows; omer*/
  size_t elsize;
  int    f;

  taucs_printf("taucs_vec_read_binary: reading binary vector %s\n",filename);

  /* Fixed by Claude, December 2026: reject a negative length and an
     unknown type instead of allocating garbage sizes or asserting. */
  if (n < 0) {
    taucs_printf("taucs_vec_read_binary: invalid length %d\n",n);
    return NULL;
  }
  if      (flags & TAUCS_DOUBLE)   elsize = sizeof(taucs_double);
  else if (flags & TAUCS_SINGLE)   elsize = sizeof(taucs_single);
  else if (flags & TAUCS_DCOMPLEX) elsize = sizeof(taucs_dcomplex);
  else if (flags & TAUCS_SCOMPLEX) elsize = sizeof(taucs_scomplex);
  else {
    taucs_printf("taucs_vec_read_binary: no data type in flags %08x\n",flags);
    return NULL;
  }
  
#ifdef OSTYPE_win32
  f = open(filename,_O_RDONLY |_O_BINARY);
#else
  f = open(filename,O_RDONLY);
#endif
  /*f = open(filename,O_RDONLY);*/

  /* Fixed by Claude, December 2026: check that the file was opened. */
  if (f < 0) {
    taucs_printf("taucs_vec_read_binary: could not open %s\n",filename);
    return NULL;
  }

  v = taucs_malloc((size_t) n * elsize);
  if (!v) { close(f); return NULL; } /* Fixed by Claude, December 2026: fd leaked */

  /* Fixed by Claude, December 2026: a file shorter than n elements used
     to return a partly uninitialized vector without any error. */
  if (!taucs_ccs_io_read_exact(f,v,(size_t) n * elsize)) {
    taucs_printf("taucs_vec_read_binary: %s is shorter than %d elements\n",
                 filename,n);
    taucs_free(v);
    close(f);
    return NULL;
  }

  close(f);

  taucs_printf("taucs_vec_read_binary: done reading\n");

  return v;
}

int
taucs_vec_write_binary(int n, int flags, void* v, char* filename)
{
  /*int   nrows; omer*/
  ssize_t bytes_read;
  int f;

  taucs_printf("taucs_vec_write_binary: writing binary vector %s\n",filename);
  
#ifdef OSTYPE_win32
  f = open(filename,
	   _O_WRONLY | _O_CREAT | _O_BINARY, 
	   _S_IREAD | _S_IWRITE | _S_IEXEC);
#else
  f = open(filename,O_WRONLY | O_CREAT | O_TRUNC, S_IRWXO | S_IRWXG | S_IRWXU);
#endif

  if (flags & TAUCS_DOUBLE) {
    bytes_read = write(f,v,n*sizeof(taucs_double));
  } else if (flags & TAUCS_SINGLE) {
    bytes_read = write(f,v,n*sizeof(taucs_single));
  } else if (flags & TAUCS_DCOMPLEX) {
    bytes_read = write(f,v,n*sizeof(taucs_dcomplex));
  } else if (flags & TAUCS_SCOMPLEX) {
    bytes_read = write(f,v,n*sizeof(taucs_scomplex));
  } else {
    assert(0);
  }

  close(f);

  taucs_printf("taucs_vec_read_binary: done reading\n");

  return 0;
}

#endif /* TAUCS_CORE_GENERAL */

/*********************************************************/
/*                                                       */
/*********************************************************/

