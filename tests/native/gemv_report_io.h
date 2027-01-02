#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>
namespace gemv_report_io{
struct Error:std::exception{
const char*phase;
int code,cleanup_code=0;
Error(const char*p,int c):phase(p),code(c){}
const char*what()const noexcept override{return "numerical report I/O failed";}
};
struct Posix{
ssize_t write(int fd,const void*d,size_t n){return::write(fd,d,n);}
int sync(int fd){return::fsync(fd);}
int close(int fd){return::close(fd);}
int replace(const char*a,const char*b){return::rename(a,b);}
int remove(const char*p){return::unlink(p);}
};
template<class IO>
void atomic_save(const std::string&path,const std::string&content,IO&io){
const auto sl=path.find_last_of('/');
const std::string dir_path=sl==std::string::npos?".":sl==0?"/":path.substr(0,sl);
const std::string pat=dir_path+"/.gemv-report-XXXXXX";
std::vector<char>tmp(pat.begin(),pat.end());tmp.push_back('\0');
int dir=::open(dir_path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
if(dir<0)throw Error("open_directory",errno);
int fd=-1;bool exists=false;
try{
fd=::mkstemp(tmp.data());
if(fd<0)throw Error("create",errno);
exists=true;
size_t off=0;
while(off<content.size()){
const auto n=io.write(fd,content.data()+off,content.size()-off);
if(n<0&&errno==EINTR)continue;
if(n<=0)throw Error("write",n<0?errno:EIO);
off+=static_cast<size_t>(n);
}
if(io.sync(fd)!=0)throw Error("sync_file",errno);
const int cf=fd;fd=-1;
if(io.close(cf)!=0)throw Error("close_file",errno);
if(io.replace(tmp.data(),path.c_str())!=0)throw Error("replace",errno);
exists=false;
if(io.sync(dir)!=0)throw Error("sync_directory",errno);
const int cd=dir;dir=-1;
if(io.close(cd)!=0)throw Error("close_directory",errno);
}catch(Error&err){
auto cl=[&](int st){if(st!=0&&err.cleanup_code==0)err.cleanup_code=errno;};
if(fd>=0)cl(io.close(fd));
if(exists){cl(io.remove(tmp.data()));cl(io.sync(dir));}
if(dir>=0)cl(io.close(dir));
throw;
}
}
inline void atomic_save(const std::string&path,const std::string&content){
Posix io;atomic_save(path,content,io);
}
}
