#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <system_error>
#include <rex/string/float_from_chars.h>
namespace {
int failures=0;
void check(bool ok,const char* name){if(!ok){std::cerr<<"FAIL: "<<name<<'\n';++failures;}}
template<class T> fast_float::from_chars_result parse(std::string_view s,T& v){
 return rex::string::detail::portable_float_from_chars(s.data(),s.data()+s.size(),v);
}
}
int main(){
 double d=0.0; float f=0.0f; std::string_view input="0.1"; auto r=parse(input,d);
 check(r.ec==std::errc{} && r.ptr==input.data()+input.size(),"double parse");
 check(std::bit_cast<std::uint64_t>(d)==0x3fb999999999999aULL,"correct rounding 0.1");
 f=0.0f; input="1.000000059604644775390625"; r=parse(input,f);
 check(r.ec==std::errc{} && std::bit_cast<std::uint32_t>(f)==0x3f800000U,"ties-to-even rounds down");
 input="1.000000178813934326171875"; r=parse(input,f);
 check(r.ec==std::errc{} && std::bit_cast<std::uint32_t>(f)==0x3f800002U,"ties-to-even rounds up to even");
 r=parse("1.401298464324817e-45",f);
 check(r.ec==std::errc{} && std::bit_cast<std::uint32_t>(f)==1U,"minimum subnormal");
 f=1.0f; r=parse("-0",f); check(r.ec==std::errc{} && std::signbit(f),"negative zero");
 d=17.0; input="+1.0"; r=parse(input,d);
 check(r.ec==std::errc::invalid_argument && r.ptr==input.data() && d==17.0,"leading plus and unchanged output");
 input="12.5tail"; r=parse(input,d); check(r.ec==std::errc{} && r.ptr==input.data()+4 && d==12.5,"partial parse pointer");
 d=17.0; r=parse("1e9999",d);
 check(r.ec==std::errc::result_out_of_range && d==17.0,"overflow and unchanged output");
 f=17.0f; r=parse("1e-9999",f);
 check(r.ec==std::errc::result_out_of_range && f==17.0f,"underflow and unchanged output");
 d=0.0; r=parse("1.25e+3",d); check(r.ec==std::errc{} && d==1250.0,"scientific notation");
 if(failures){std::cerr<<failures<<" checks failed\n";return 1;}
 std::cout<<"fast_float compatibility checks passed\n"; return 0;
}
