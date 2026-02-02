
import numpy as np
import uncertainties 
from uncertainties import ufloat as u
from uncertainties.umath import sin,cos
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy import integrate
import matplotlib.image as mpimg

#%%Parameters with 1sigma
#These parameters come from the paper 'the fine structure of the mean magnetic field in M31'
#Indrajit Paul et al, 2025
nphis = 200
nm = 5
phis = np.linspace(0,2*np.pi,nphis)

#in radians per metre^2, units cancel immediately
R = np.array([[u(157,20),u(173,20),u(217,20),u(199,23)],[u(57,20),u(89,20),u(104,17),u(49,19)],[u(55,10),u(55,10),u(69,20),u(107,21)],[u(111,18),u(63,13),u(60,10),u(72,14)],[0,0,0,u(36,12)]])

#in degrees -> radians
pdeg = np.array([[u(-16,2),u(-15,2),u(-15,2),u(-22,2)],[u(-28,10),u(-12,5),u(30,10),u(22,20)],[u(38,16),u(24,16),u(-49,9),u(-34,7)],[u(7,6),u(0,8),u(9,11),u(13,12)],[0,0,0,u(38,27)]])

betadeg = np.array([[0,0,0,0],[u(69,30),u(36,10),u(32,6),u(20,14)],[u(-48,4),u(-53,5),u(42,6),u(21,6)],[u(-23,2),u(-33,4),u(-36,4),u(-50,3)],[0,0,0,u(-43,4)]])

p = pdeg*(np.pi/180)
beta = betadeg*(np.pi/180)

#in kilometres per second
vKm = np.array([(239.8+235.6)/2,(251.8+253.0)/2,(266.8),(265.2)])

#in kiloparsecs per Gigayear
v = vKm*1.022

#in kiloparsecs
radii = np.linspace(7, 13, 4)
h = np.array([0.55,0.55,0.9,1.3])


#in per gigayear
omg = (v/radii)
#setting omg to omgR
#List of interesting values for OmgB and conclusions
#Corotation Radius of 16kpc gives OmgB = 17 however this gives -ve TTC's almost everywhere
#Above OmgB = 22, the average values of TTC's are positive in each ring (with errors)
#Above OmgB = 23, all Beta's are positive
#Above OmgB = 28, all Alpha's (and thus TTC's) are positive, however the magnitude is small
#Around OmgB = 35 we see closer to the expected magnitudes
omg -= 35
#in per gigayear per kiloparsec
DrOmg = np.array([-1.886, -0.914191, -0.891404, -0.742453])
omg=np.zeros(4)

rcase = 'no_r'
#in per centimetres^3, units cancel immediately
n = np.array([0.028,0.032,0.035,0.021])

#%%Functions
i = np.cos(75*np.pi/180)/1620

def Br(r,phi):
    Br = 0
    for m in np.arange(0,nm):
        Br += (i/(n[r]*h[r]))*R[m,r]*sin(p[m,r])*cos(m*(phis[phi]-beta[m,r]))
    return Br

def DpBr(r,phi):
    DpBr = 0
    for m in np.arange(0,nm):
        DpBr += -m*(i/(n[r]*h[r]))*R[m,r]*sin(p[m,r])*sin(m*(phis[phi]-beta[m,r]))
    return DpBr

def D2pBr(r,phi):
    D2pBr = 0
    for m in np.arange(0,nm):
        D2pBr += -m*m*(i/(n[r]*h[r]))*R[m,r]*sin(p[m,r])*cos(m*(phis[phi]-beta[m,r]))
    return D2pBr

def Bp(r,phi):
    Bp = 0
    for m in np.arange(0,nm):
        Bp += (i/(n[r]*h[r]))*R[m,r]*cos(p[m,r])*cos(m*(phis[phi]-beta[m,r]))
    return Bp

def DpBp(r,phi):
    DpBp = 0
    for m in np.arange(0,nm):
        DpBp += -m*(i/(n[r]*h[r]))*R[m,r]*cos(p[m,r])*sin(m*(phis[phi]-beta[m,r]))
    return DpBp

def D2pBp(r,phi):
    D2pBp = 0
    for m in np.arange(0,nm):
        D2pBp += -m*m*(i/(n[r]*h[r]))*R[m,r]*cos(p[m,r])*cos(m*(phis[phi]-beta[m,r]))
    return D2pBp
        
        

def AlphaBeta(OmgB=None,FrozenIn=True):    
    
    omg = (v/radii)
    if OmgB !=None:
        FrozenIn = False
        omg -= OmgB

    if FrozenIn == True:
        omg = np.zeros(4)

    #%%Functions of coefficients
    rcase = 'no_r'
    
    #Does not depent on r-treatment
    def G(r,phi):
        return -(np.pi*Bp(r, phi))/(2*h[r])
    
    def H(r,phi,rcase='no_r'):
        x1 = D2pBr(r, phi)/(radii[r]**2)
        x2 = (np.pi**2 * Br(r, phi))/(4*h[r]**2)
        x3 = Br(r,phi)/(radii[r]**2)
        x4 = (2*DpBp(r,phi))/(radii[r]**2)
        if rcase == 'no_r':
            return x1-x2
        elif rcase == 'no_drb':
            return x1-x2-x3-x4

    def I(r,phi,rcase='no_r'):
        x1 = DpBr(r, phi)/(radii[r]**2)
        x2 = Bp(r,phi)/(radii[r]**2)
        if rcase == 'no_r':
            return x1
        elif rcase == 'no_drb':
            return x1-x2

    #Does not depend on r-treatment
    def J(r,phi):
        return omg[r]*DpBr(r, phi)

    #Does not depend on r-treatment
    def K(r,phi):
        return (np.pi*Br(r, phi))/(2*h[r])

    def L(r,phi,rcase='no_r'):
        x1 = DpBp(r, phi)/(radii[r]**2)
        x2 = (np.pi**2 *Bp(r, phi))/(4*h[r]**2)
        x3 = Bp(r,phi)/(radii[r]**2)
        x4 = (2*DpBr(r,phi))/(radii[r]**2)
        if rcase == 'no_r':
            return x1-x2
        elif rcase == 'no_drb':
            return x1-x2-x3+x4

    #Does not depend on r-treatment
    def M(r,phi):
        x1 = omg[r]*DpBp(r,phi)
        x2 = radii[r]*DrOmg[r]*Br(r, phi)
        return x1-x2
    
    #%%Perturbation Theory Approach    
    #Average values
    Ibar = np.tile(0.000000000000000,4)
    Hbar = np.tile(0.000000000000000,4)
    
    idummy = np.tile(0.000000000000000,(len(radii),len(phis)))
    hdummy = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            idummy[r,phi] = I(r,phi).n 
            hdummy[r,phi] = ((H(r, phi)-(G(r, phi)*L(r, phi))/(K(r, phi)))).n
        
        Ibar[r] = (1/(2*np.pi)) * integrate.trapezoid(idummy[r,:],dx=((2*np.pi)/len(phis)))
        Hbar[r] = (1/(2*np.pi)) * integrate.trapezoid(hdummy[r,:],dx=((2*np.pi)/len(phis)))
        
    Eps = Ibar/Hbar
    
    def X(r,phi):
        return I(r, phi)/Ibar[r]
    
    def Y(r,phi):
        return ((H(r, phi)-(G(r, phi)*L(r, phi))/(K(r, phi))))/Hbar[r]
    
    def Z(r,phi):
        return (J(r, phi) - (G(r, phi)*M(r, phi))/(K(r, phi)))/Hbar[r]
    
    Beta0 = np.tile(0.000000000000000,(len(radii),len(phis)))
    Beta0Unc = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            Beta0[r,phi] = (Z(r, phi)/Y(r, phi)).n 
            Beta0Unc[r,phi] = (Z(r, phi)/Y(r, phi)).s
    
            
    def BetaNext(BetaPrev):
        BNext = np.tile(0.000000000000000,(len(radii),len(phis)))
        BNextUnc = np.tile(0.000000000000000,(len(radii),len(phis)))
        
        for r in np.arange(0,len(radii)):
            diff = BetaPrev[r,:]  
            Diff = np.gradient(diff)
            
            for phi in np.arange(0,len(phis)):
                BNext[r,phi] = (-(X(r, phi)/Y(r, phi)) * Diff[phi]).n
                BNextUnc[r,phi] = (-(X(r, phi)/Y(r, phi)) * Diff[phi]).s
    
        return BNext,BNextUnc 
    
    Beta1, Beta1Unc = BetaNext(Beta0)
    Beta2, Beta2Unc = BetaNext(Beta1)
    #Beta = sum over i eps^i Betai
    
    #ß, α
    
    BetaM31 = np.tile(0.000000000000000,(len(radii),len(phis)))
    BetaM31Unc = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    AlphaM31 = np.tile(0.000000000000000,(len(radii),len(phis)))
    AlphaM31Unc = np.tile(0.000000000000000,(len(radii),len(phis)))
    
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            b = u(Beta0[r,phi],Beta0Unc[r,phi]) + Eps[r]*u(Beta1[r,phi],Beta1Unc[r,phi]) + (Eps[r]**2)*u(Beta2[r,phi],Beta2Unc[r,phi])
            a = (M(r, phi) - L(r, phi)*b)/(K(r, phi))
            
            BetaM31[r,phi] = b.n
            BetaM31Unc[r,phi] = b.s 
            
            AlphaM31[r,phi] = a.n 
            AlphaM31Unc[r,phi] = a.s

    return AlphaM31, AlphaM31Unc, BetaM31, BetaM31Unc


#%%Beta Plot
def BetaPlot(B,BUnc):
    plt.ion()
    rs, ps = B.shape
    for r in np.arange(0,rs):
        plt.errorbar(phis,B[r,:],BUnc[r,:],alpha=0.5)
        plt.ylim(0,B.max()+BUnc.max())
        plt.xlim(0,2*np.pi)
        plt.xlabel(r'$\phi$')
        plt.ylabel(r'$\beta$ in kpc$^2$ Gyr$^{-1}$')
        plt.title(r'$\beta$ in M31'.format(radii[r]))
        plt.legend(['7 kpc','9 kpc','11 kpc','13 kpc'])

    plt.plot(phis,B[0,:],lw=3,color='blue')
    plt.plot(phis,B[1,:],lw=3,color='yellow')
    plt.plot(phis,B[2,:],lw=3,color='green')
    plt.plot(phis,B[3,:],lw=3,color='red')


#%%Alpha PLot

def AlphaPlot(A,AUnc):
    plt.ion()
    rs, ps = A.shape
    for r in np.arange(0,rs):
        plt.errorbar(phis,A[r,:],AUnc[r,:],alpha=0.5)
        plt.ylim(0,A.max()+AUnc.max())
        plt.xlim(0,2*np.pi)
        plt.xlabel(r'$\phi$')
        plt.ylabel(r'$\alpha$ in kpc Gyr$^{-1}$')
        plt.title(r'$\alpha$ in M31'.format(radii[r]))
        plt.legend(['7 kpc','9 kpc','11 kpc','13 kpc'])

    plt.plot(phis,A[0,:],lw=3,color='blue')
    plt.plot(phis,A[1,:],lw=3,color='yellow')
    plt.plot(phis,A[2,:],lw=3,color='green')
    plt.plot(phis,A[3,:],lw=3,color='red')

#%%polar plot
def Polar(Array,title=None,label=None):
    r = []
    theta = []
    a = []
    rs, ps = Array.shape
    for i in np.arange(1,ps):
        for j in np.arange(0,rs):
            r.append(radii[j])
            theta.append(phis[i])
            if Array[j,i] >=0:
                a.append(Array[j,i])
            else:
                a.append(-1e-10)

    area = np.array(a)*10
    colors = np.array(a)


    fig = plt.figure(dpi=150)
    ax = fig.add_subplot(projection='polar')
    c = ax.scatter(theta, r,c=colors, cmap='Reds', alpha=1,s=area)
    ax.set_rorigin(0)
    ax.set_theta_zero_location('N')
    ax.set_title(title)
    ax.set_yticks(radii)
    ax.set_xticks([0])
    plt.colorbar(c,label=label)
    plt.show()

#Average Values
def Av(Array,ArrayUnc):
    rs, ps = Array.shape
    A = np.zeros(rs)
    AUnc = np.zeros(rs)

    for r in np.arange(0,rs):
        for phi in np.arange(0,ps):
            A[r] += Array[r,phi]
            AUnc[r] += ArrayUnc[r,phi]


    A /= nphis
    AUnc /= nphis

    plt.errorbar(radii,A,AUnc,ls = 'dotted')
    plt.scatter(radii,A)
    plt.xlabel('radius in kpc')
    plt.ylim(0,A.max()+AUnc.max())
    plt.show()

def Ax(AB):
    Data = np.zeros(4)
    DataUnc = np.zeros(4) 
    if AB == 'A':
        for r in np.arange(0,4):
            d = -((2*h[r])/np.pi) * radii[r] *DrOmg[r] * (sin(p[0,r])**2)
            Data[r] = d.n
            DataUnc[r] = d.s
        plt.scatter(radii,Data)
        plt.errorbar(radii,Data,DataUnc)
        plt.ylabel(r'$\alpha$ in kpc Gyr$^{-1}$')
        plt.xlabel(r'radius $r$ in kpc')
        plt.ylim(0,max(Data+DataUnc)*1.1)
        plt.show()

    if AB == 'B':
        for r in np.arange(0,4):
            d = ((2*h[r]**2)/(np.pi**2)) * radii[r] * DrOmg[r] * sin(2*p[0,r])
            Data[r] = d.n
            DataUnc[r] = d.s
        plt.scatter(radii,Data)
        plt.errorbar(radii,Data,DataUnc)
        plt.ylabel(r'$\beta$ in kpc$^2$ Gyr$^{-1}$')
        plt.xlabel(r'radius $r$ in kpc')
        plt.ylim(0,max(Data+DataUnc)*1.1)
        plt.show()


def TestPlot(func,separate=False,unc=True,error=True):
    #func is a function of r and phi
    Test = np.tile(0.000000000000000,(len(radii),len(phis)))
    TestUnc = np.tile(0.000000000000000,(len(radii),len(phis)))
        
    for r in np.arange(0,len(radii)):
        for phi in np.arange(0,len(phis)):
            if unc ==True:        
                Test[r,phi] = (func(r,phi)).n 
                TestUnc[r,phi] = (func(r,phi)).s 
            else:
                Test[r,phi] = func(r,phi)
            
         
    if separate ==True:
        if error == False:
            for r in np.arange(0,len(radii)):
                plt.plot(phis,Test[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {} at $r$={}'.format(func,radii[r]))        
                plt.show()
        
        else:
            for r in np.arange(0,len(radii)):
                plt.errorbar(phis,Test[r,:],TestUnc[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {} at $r$={}'.format(func,radii[r]))        
                plt.show()
        
    else:
        
        if error == False:
            for r in np.arange(0,len(radii)):
                plt.plot(phis,Test[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {}'.format(func))   
            plt.show()
                
        else:
            for r in np.arange(0,len(radii)):
                plt.errorbar(phis,Test[r,:],TestUnc[r,:])
                plt.xlabel(r'$\phi$')
                plt.title(r'Plot of {} at $r$={}'.format(func,radii[r]))        
            plt.show()
    

#%%Justification of use of perturbation theory

def Criterion(r,phi):
    x0 = (np.pi**2)/4
    x1 = (Br(r,phi)**2) + (Bp(r,phi)**2)
    x2 = abs(Br(r, phi))
    x3 = abs(DpBr(r,phi) - Bp(r,phi))
    return x0*(x1/(x2*x3))

#h^2/r^2 is of order 0.001 so this condition holds strongly!!!

def ABOmg():
    omgb = np.arange(0,81)
    Abar = np.zeros([len(radii),len(omgb)])
    Bbar = np.zeros([len(radii),len(omgb)])
    Arange = np.zeros([len(radii),len(omgb)])
    Brange = np.zeros([len(radii),len(omgb)])

    for o in np.arange(0,len(omgb)):
        a, au, b, bu = AlphaBeta(OmgB=omgb[o])
        for r in np.arange(0,len(radii)):
            Abar[r,o] = a[r,:].mean()
            Bbar[r,o] = b[r,:].mean()
            Arange[r,o] = a[r,:].max() - a[r,:].min()
            Brange[r,o] = b[r,:].max() - b[r,:].min()

        print(o)

    return Abar, Bbar, Arange, Brange










#Old Functions, incorrect
'''

#%%Functions of coefficients

def J(r,phi):
    return omg[r]*DpBr(r, phi)

def G(r,phi):
    return -(np.pi*Bp(r, phi))/(2*h[r])

def H(r,phi):
    x1 = D2pBr(r, phi)/(radii[r]**2)
    x2 = DpBp(r, phi) /(radii[r]**2)
    x3 = (np.pi**2 * Br(r, phi))/(4*h[r]**2)
    return x1-x2-x3

def I(r,phi):
    x1 = DpBr(r, phi)/(radii[r]**2)
    x2 = Bp(r, phi)/(radii[r]**2)
    return x1-x2

def M(r,phi):
    x1 = omg[r]*Br(r, phi)
    x2 = radii[r]*DrOmg[r]*Br(r, phi)
    return -x1-x2

def K(r,phi):
    return (np.pi*Br(r, phi))/(2*h[r])

def L(r,phi):
    x1 = DpBr(r, phi)/(radii[r]**2)
    x2 = Bp(r, phi)/(radii[r]**2)
    x3 = (np.pi**2 *Bp(r, phi))/(4*h[r]**2)
    return x1-x2-x3
'''
