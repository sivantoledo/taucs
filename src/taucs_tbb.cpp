/*********************************************************/
/* TAUCS                                                 */
/* minimal C++ wrapper around TBB, callable from C       */
/*********************************************************/

/*
  This file is the only C++ source in TAUCS. It exposes a
  small C interface that replaces the Cilk-5 constructs used
  in taucs_sn_llt.c and taucs_linsolve.c:

    Cilk_init/Cilk_terminate -> taucs_tbb_init/taucs_tbb_terminate
    Cilk_active_size         -> taucs_tbb_max_concurrency()
    Self                     -> taucs_tbb_thread_index()
    spawn ...; sync;         -> taucs_tbb_group_{create,spawn,wait,free}
    inlet (atomic w.r.t.     -> taucs_tbb_mutex_{create,lock,unlock,free}
      the parent frame)

  It deliberately does not include taucs.h, which pulls in
  C99 complex.h and the TAUCS malloc macros; neither is valid
  or needed in C++. No C++ exception crosses into C: the
  entry points that can throw catch the exception and
  degrade to serial execution.

  The file is always compiled (it belongs to the LLT module).
  TAUCS_TBB is defined in taucs_config_tests.h only when the
  configure-time test progs/taucs_tbb_test.cpp built and ran,
  i.e., in a TBB variant such as darwin_tbb. Otherwise the
  functions below are serial stubs that need neither TBB nor
  the C++ runtime library, so C programs link as before.

  Claude, Dec 2026
*/

#include <cstddef>
#include <taucs_config_tests.h>

#ifdef TAUCS_TBB
#include <new>

#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/mutex.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>
#endif

extern "C" {
  void* taucs_tbb_init(int nproc, size_t stacksize);
  void  taucs_tbb_terminate(void* context);

  int   taucs_tbb_max_concurrency(void);
  int   taucs_tbb_thread_index(void);

  void* taucs_tbb_group_create(void);
  void  taucs_tbb_group_spawn(void* group, void (*f)(void*), void* arg);
  int   taucs_tbb_group_wait(void* group);
  void  taucs_tbb_group_free(void* group);

  void* taucs_tbb_mutex_create(void);
  void  taucs_tbb_mutex_lock(void* mutex);
  void  taucs_tbb_mutex_unlock(void* mutex);
  void  taucs_tbb_mutex_free(void* mutex);
}

#ifdef TAUCS_TBB

/*********************************************************/
/* initialization (replaces Cilk_init/Cilk_terminate)    */
/*********************************************************/

/*
  nproc <= 0 means no limit on the number of threads;
  stacksize == 0 keeps TBB's default worker stack size.
  The returned context must be passed to taucs_tbb_terminate,
  which lifts the limits. Returns NULL on failure, in which
  case TBB simply runs with its defaults.
*/

struct taucs_tbb_context {
  tbb::global_control* nproc;
  tbb::global_control* stack;
};

void* taucs_tbb_init(int nproc, size_t stacksize) {
  taucs_tbb_context* c = new (std::nothrow) taucs_tbb_context;
  if (!c) return NULL;
  c->nproc = NULL;
  c->stack = NULL;
  try {
    if (nproc > 0)
      c->nproc = new tbb::global_control(tbb::global_control::max_allowed_parallelism,
					 (size_t) nproc);
    if (stacksize > 0)
      c->stack = new tbb::global_control(tbb::global_control::thread_stack_size,
					 stacksize);
  } catch (...) {
    taucs_tbb_terminate(c);
    return NULL;
  }
  return c;
}

void taucs_tbb_terminate(void* context) {
  taucs_tbb_context* c = (taucs_tbb_context*) context;
  if (!c) return;
  delete c->nproc;
  delete c->stack;
  delete c;
}

/*********************************************************/
/* thread identity (replaces Cilk_active_size and Self)  */
/*********************************************************/

/*
  Every thread index returned by taucs_tbb_thread_index is
  in [0,taucs_tbb_max_concurrency()), so an array of that
  size can hold per-thread scratch space (the bitmaps in the
  multifrontal factorization). A thread that is not yet
  attached to an arena (the main thread before its first
  wait) gets 0, the slot TBB reserves for the external thread.
*/

int taucs_tbb_max_concurrency(void) {
  return tbb::this_task_arena::max_concurrency();
}

int taucs_tbb_thread_index(void) {
  int i = tbb::this_task_arena::current_thread_index();
  return (i < 0) ? 0 : i;
}

/*********************************************************/
/* fork-join (replaces spawn and sync)                   */
/*********************************************************/

/*
  A group is created per procedure instance that spawns.
  taucs_tbb_group_spawn(g,f,arg) runs f(arg) as a task,
  taucs_tbb_group_wait(g) waits for all of them (sync).
  arg must stay valid until the wait returns. If the group
  is NULL or a task cannot be created, f(arg) runs inline,
  so the computation is still correct, only serial.
  The wait returns 0, or -1 if a task threw an exception.
*/

void* taucs_tbb_group_create(void) {
  return new (std::nothrow) tbb::task_group;
}

void taucs_tbb_group_spawn(void* group, void (*f)(void*), void* arg) {
  tbb::task_group* g = (tbb::task_group*) group;
  if (g) {
    try {
      g->run([f,arg]{ f(arg); });
      return;
    } catch (...) {
      /* could not create the task; fall through and run inline */
    }
  }
  f(arg);
}

int taucs_tbb_group_wait(void* group) {
  tbb::task_group* g = (tbb::task_group*) group;
  if (!g) return 0;
  try {
    g->wait();
  } catch (...) {
    return -1;
  }
  return 0;
}

void taucs_tbb_group_free(void* group) {
  delete (tbb::task_group*) group;
}

/*********************************************************/
/* mutual exclusion (replaces the atomicity of inlets)   */
/*********************************************************/

/*
  tbb::mutex spins briefly and then suspends the thread.
  Never call into TBB (spawn, wait, or the parallel BLAS
  routines) while holding the lock: a thread that waits
  may pick up a task that tries to take the same lock,
  and tbb::mutex is not recursive.
*/

void* taucs_tbb_mutex_create(void) {
  return new (std::nothrow) tbb::mutex;
}

void taucs_tbb_mutex_lock(void* mutex) {
  ((tbb::mutex*) mutex)->lock();
}

void taucs_tbb_mutex_unlock(void* mutex) {
  ((tbb::mutex*) mutex)->unlock();
}

void taucs_tbb_mutex_free(void* mutex) {
  delete (tbb::mutex*) mutex;
}

#else /* not TAUCS_TBB */

/*********************************************************/
/* serial stubs, used when TBB is not available          */
/*********************************************************/

/*
  One thread, no tasks: spawn runs the function inline and
  wait has nothing to do. The mutex functions return and take
  a dummy non-NULL handle, so callers that check for NULL
  still work. Nothing here uses new, delete or exceptions.
*/

static char taucs_tbb_dummy;

void* taucs_tbb_init(int nproc, size_t stacksize) { return NULL; }
void  taucs_tbb_terminate(void* context) {}

int   taucs_tbb_max_concurrency(void) { return 1; }
int   taucs_tbb_thread_index(void)    { return 0; }

void* taucs_tbb_group_create(void) { return NULL; }
void  taucs_tbb_group_spawn(void* group, void (*f)(void*), void* arg) { f(arg); }
int   taucs_tbb_group_wait(void* group) { return 0; }
void  taucs_tbb_group_free(void* group) {}

void* taucs_tbb_mutex_create(void) { return &taucs_tbb_dummy; }
void  taucs_tbb_mutex_lock(void* mutex) {}
void  taucs_tbb_mutex_unlock(void* mutex) {}
void  taucs_tbb_mutex_free(void* mutex) {}

#endif /* TAUCS_TBB */

/*********************************************************/
/* end of file                                           */
/*********************************************************/
