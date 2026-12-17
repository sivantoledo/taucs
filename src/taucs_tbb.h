/*********************************************************/
/* TAUCS                                                 */
/* C interface to the TBB wrapper in taucs_tbb.cpp       */
/* Claude, Dec 2026                                      */
/*********************************************************/

/*
  These functions are always available. When TAUCS_TBB is
  defined (in taucs_config_tests.h) they use TBB; otherwise
  they are serial stubs: one thread, spawned functions run
  inline. See taucs_tbb.cpp for the details of each one.

  Rules for callers:
  - the argument of taucs_tbb_group_spawn must stay valid
    until taucs_tbb_group_wait returns;
  - never spawn, wait, or call a routine that does, while
    holding a lock from taucs_tbb_mutex_lock;
  - per-thread scratch space indexed by taucs_tbb_thread_index()
    must not hold data across a spawn or wait, because other
    tasks may run on the same thread meanwhile and reuse it.
*/

#ifndef TAUCS_TBB_H
#define TAUCS_TBB_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* replaces Cilk_init/Cilk_terminate; nproc<=0 or stacksize==0 keep the defaults */
void* taucs_tbb_init(int nproc, size_t stacksize);
void  taucs_tbb_terminate(void* context);

/* replace Cilk_active_size and Self */
int   taucs_tbb_max_concurrency(void);
int   taucs_tbb_thread_index(void);

/* fork-join, replaces spawn and sync */
void* taucs_tbb_group_create(void);
void  taucs_tbb_group_spawn(void* group, void (*f)(void*), void* arg);
int   taucs_tbb_group_wait(void* group);
void  taucs_tbb_group_free(void* group);

/* mutual exclusion, replaces the atomicity of inlets */
void* taucs_tbb_mutex_create(void);
void  taucs_tbb_mutex_lock(void* mutex);
void  taucs_tbb_mutex_unlock(void* mutex);
void  taucs_tbb_mutex_free(void* mutex);

#ifdef __cplusplus
}
#endif

#endif /* TAUCS_TBB_H */
