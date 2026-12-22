#define _GNU_SOURCE
#include <sys/wait.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char** argv) {
  if(argc<2)return 2;
  struct timespec a,b; clock_gettime(CLOCK_MONOTONIC,&a);
  pid_t pid=fork();
  if(pid<0)return 2;
  if(!pid){execvp(argv[1],argv+1);perror("exec");_exit(127);}
  int status; struct rusage r; if(wait4(pid,&status,0,&r)<0)return 2;
  clock_gettime(CLOCK_MONOTONIC,&b);
  fprintf(stderr,"MEASURE %.9f %.9f %ld\n",b.tv_sec-a.tv_sec+(b.tv_nsec-a.tv_nsec)*1e-9,r.ru_utime.tv_sec+r.ru_utime.tv_usec*1e-6,r.ru_maxrss);
  return WIFEXITED(status)?WEXITSTATUS(status):128+WTERMSIG(status);
}
