#include "e0.h"
#include <string.h>
static float phi(float z){return .5f*(z+z*z+z*z*z);}
void e0_pack(const e0_micro*m,e0_padded*p){memset(p,0,sizeof *p);for(unsigned o=0;o<4;o++)for(unsigned d=0;d<5;d++)memcpy(p->w[o][d],m->w[o][d],6*sizeof(float));}
void e0_direct(const e0_micro*m,const float*x,float*y){for(unsigned o=0;o<4;o++){float s=0;for(unsigned n=0;n<6;n++){float z=0;for(unsigned d=0;d<5;d++)z+=m->w[o][d][n]*x[d];s+=phi(z);}y[o]=s;}}
void e0_lane(const e0_padded*m,const float*x,float*y){for(unsigned o=0;o<4;o++){float z[8]={0};for(unsigned d=0;d<5;d++)for(unsigned n=0;n<8;n++)z[n]+=m->w[o][d][n]*x[d];float v[8];for(unsigned n=0;n<8;n++)v[n]=phi(z[n]);float s=0;for(unsigned n=0;n<6;n++)s+=v[n];y[o]=s;}}
void e0_project(const e0_micro*m,e0_moments*p){for(unsigned o=0;o<4;o++){unsigned k=0;for(unsigned i=0;i<5;i++){double s=0;for(unsigned n=0;n<6;n++)s+=.5*(double)m->w[o][i][n];p->c[o][k++]=(float)s;}for(unsigned i=0;i<5;i++)for(unsigned j=i;j<5;j++){double s=0;for(unsigned n=0;n<6;n++)s+=.5*(i==j?1:2)*(double)m->w[o][i][n]*m->w[o][j][n];p->c[o][k++]=(float)s;}for(unsigned i=0;i<5;i++)for(unsigned j=i;j<5;j++)for(unsigned l=j;l<5;l++){double s=0;for(unsigned n=0;n<6;n++)s+=.5*(i==l?1:(i==j||j==l?3:6))*(double)m->w[o][i][n]*m->w[o][j][n]*m->w[o][l][n];p->c[o][k++]=(float)s;}}}
void e0_poly(const e0_moments*p,const float*x,float*y){float v[55];unsigned k=0;for(unsigned i=0;i<5;i++)v[k++]=x[i];for(unsigned i=0;i<5;i++)for(unsigned j=i;j<5;j++)v[k++]=x[i]*x[j];for(unsigned i=0;i<5;i++)for(unsigned j=i;j<5;j++)for(unsigned l=j;l<5;l++)v[k++]=x[i]*x[j]*x[l];for(unsigned o=0;o<4;o++){float s=0;for(unsigned j=0;j<55;j++)s+=p->c[o][j]*v[j];y[o]=s;}}
/* Domain-conditioned fixture feature map, NOT a trained byte head. */
void e0_features(const mr_frame*f,unsigned a,float*x){x[0]=f->local[a]/4096.f;x[1]=f->local[a+3]/4096.f;x[2]=f->pub[a].value[a]/4096.f;x[3]=f->pub[a].id?1.f:0.f;x[4]=(float)a-1.f;}
