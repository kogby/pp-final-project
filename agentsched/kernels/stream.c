// STREAM-style triad a[i] = b[i] + s*c[i] across T threads.
// Used as a synthetic "bandwidth hog" tool and as a bandwidth probe.
//
//   stream <threads> <MiB per array> <passes>
// Each thread sweeps its slice of the arrays <passes> times. The work is fixed, so
// under contention the run takes longer. Prints achieved GB/s over the sweeps
// (3 arrays * 8 B per element per pass) and the sweep time.
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct {
  double *a, *b, *c;
  size_t n;
  long passes;
  double secs;  // sweep time, after first touch
} job_t;

static void *run(void *p) {
  job_t *j = p;
  for (size_t i = 0; i < j->n; i++) { j->b[i] = 1.0; j->c[i] = 2.0; j->a[i] = 0.0; }
  double t0 = now();
  for (long k = 0; k < j->passes; k++) {
    double s = 3.0 + (double)k;  // differs per pass, so passes cannot be folded
    for (size_t i = 0; i < j->n; i++) j->a[i] = j->b[i] + s * j->c[i];
  }
  j->secs = now() - t0;
  return NULL;
}

int main(int argc, char **argv) {
  int T = argc > 1 ? atoi(argv[1]) : 4;
  size_t mib = argc > 2 ? atol(argv[2]) : 256;
  long passes = argc > 3 ? atol(argv[3]) : 100;
  if (T < 1) T = 1;
  if (T > 256) T = 256;
  size_t n = mib * 1024 * 1024 / 8 / T;  // elements per array per thread

  pthread_t th[256];
  job_t jobs[256];
  for (int t = 0; t < T; t++) {
    jobs[t] = (job_t){malloc(n * 8), malloc(n * 8), malloc(n * 8), n, passes, 0};
    pthread_create(&th[t], NULL, run, &jobs[t]);
  }
  double secs = 0, check = 0;
  for (int t = 0; t < T; t++) {
    pthread_join(th[t], NULL);
    if (jobs[t].secs > secs) secs = jobs[t].secs;
    check += jobs[t].a[n / 2];
  }
  double bytes = 3.0 * 8.0 * (double)n * T * passes;
  printf("%.2f GB/s  (%d threads, %zu MiB/array, %ld passes, %.2f s sweep, check %.0f)\n",
         secs > 0 ? bytes / secs / 1e9 : 0.0, T, mib, passes, secs, check);
  return 0;
}
