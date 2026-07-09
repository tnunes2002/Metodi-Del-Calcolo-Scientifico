%% trapezoidal rule su intervallo [a,b] per la funzione f

function [I]=trapezi(a,b,f)

I=0.5*(b-a)*(f(a) + f(b));

return