%% Cavalieri-Simpson rule su intervallo [a,b] per la funzione f

function [I]=Cavalieri_Simpson(a,b,f)

I=((b-a)/6)*( f(a) + 4*f((a+b)/2) + f(b));

return