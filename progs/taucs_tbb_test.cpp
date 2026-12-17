/*********************************************************/
/* TAUCS                                                 */
/* configure-time test: can we build TBB programs?       */
/* Claude, Dec 2026                                      */
/*********************************************************/

/*
  This test is compiled with $(CXX) $(CXXFLAGS) and linked
  with $(LD) $(LDFLAGS) $(LIBS), exactly like programs that
  use the TBB wrapper in src/taucs_tbb.cpp. If it compiles,
  links and runs, it appends TAUCS_TBB to the tests header.
  It uses the same TBB features as the wrapper.
*/

#include <stdio.h>
#include <stdlib.h>

#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/mutex.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>

static tbb::mutex m;
static long       sum = 0;

static void f(long lo, long hi)
{
  if (hi-lo <= 1000) {
    long s = 0;
    long i;
    for (i=lo; i<hi; i++) s += i;
    tbb::mutex::scoped_lock lock(m);
    sum += s;
    return;
  }

  long mid = (lo+hi)/2;
  tbb::task_group g;
  g.run([lo,mid]{ f(lo,mid); });
  f(mid,hi);
  g.wait();
}

int main(int argc, char* argv[])
{
  FILE* file;
  long  n = 100000;

  {
    tbb::global_control c(tbb::global_control::max_allowed_parallelism,2);
    f(0,n);
  }

  if (sum != n*(n-1)/2) {
    printf("TBB test computed a wrong result (%ld instead of %ld)\n",sum,n*(n-1)/2);
    return 1;
  }

  printf("\n\n");
  printf("Compiling TBB succeeded (max concurrency %d)\n",
	 tbb::this_task_arena::max_concurrency());
  printf("\n\n");

  if (argc < 2) {
    printf("usage: %s tests-header-file\n",argv[0]);
    return 1;
  }

  file = fopen( argv[1], "a" );
  if ( file == NULL ) {
    printf("Problem opening file.\n");
    return 1;
  }

  fprintf(file, "/* Can we compile and link TBB programs? */\n");
  fprintf(file, "#define TAUCS_TBB\n");
  fclose( file );

  return 0;
}
