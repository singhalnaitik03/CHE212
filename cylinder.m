clc; clear; close all;

%% --- DATA ---
data    = readmatrix('cylinder_clean.xlsx');
T_exp_C = data(:,2);
t_exp   = (0:length(T_exp_C)-1)';
T_exp   = T_exp_C + 273.15;
T_inf   = 25 + 273.15;
T_i     = T_exp(1);

R       = 0.02;
H       = 0.08;
k_solid = 0.43;
rho     = 1607;
Cp      = 1100;
alpha   = k_solid / (rho * Cp);

Tf      = (T_i + T_inf) / 2;
g       = 9.81;
beta    = 1 / Tf;
nu      = 1.5e-5;
Pr      = 0.7;
k_fluid = 0.026;

D  = 2 * R;
Gr = g * beta * (T_i - T_inf) * D^3 / nu^2;
Ra = Gr * Pr;
Nu = (0.60 + (0.387 * Ra^(1/6)) / (1 + (0.559/Pr)^(9/16))^(8/27))^2;
h  = Nu * k_fluid / D;

Bi_r = h * R     / k_solid;
Bi_z = h * (H/2) / k_solid;

fun_r   = @(lam) lam .* besselj(1,lam) ./ besselj(0,lam) - Bi_r;

% First root (between 0 and 2.4048)
lambda1 = fzero(fun_r, 1.0); 
A_r1    = (2 * besselj(1,lambda1)) / ...
          (lambda1 * (besselj(0,lambda1)^2 + besselj(1,lambda1)^2));

% Second root (between 3.8317 and 5.5201)
lambda2 = fzero(fun_r, 4.0); 
A_r2    = (2 * besselj(1,lambda2)) / ...
          (lambda2 * (besselj(0,lambda2)^2 + besselj(1,lambda2)^2));

% Third root (between 7.0156 and 8.6537)
lambda3 = fzero(fun_r, 7.5); 
A_r3    = (2 * besselj(1,lambda3)) / ...
          (lambda3 * (besselj(0,lambda3)^2 + besselj(1,lambda3)^2));

fun_z = @(mu) mu .* tan(mu) - Bi_z;

% First root (between 0 and pi/2 ~ 1.57)
mu1   = fzero(fun_z, 1.0); 
A_z1  = (4 * sin(mu1)) / (2*mu1 + sin(2*mu1));

% Second root (between pi and 3*pi/2 ~ 4.71)
mu2   = fzero(fun_z, 4.0); 
A_z2  = (4 * sin(mu2)) / (2*mu2 + sin(2*mu2));

% Third root (between 2*pi and 5*pi/2 ~ 7.85)
mu3   = fzero(fun_z, 7.0); 
A_z3  = (4 * sin(mu3)) / (2*mu3 + sin(2*mu3));

fprintf('Nu      = %.4f\n',   Nu);
fprintf('h       = %.4f W/(m2.K)\n', h);
fprintf('Bi_r    = %.6f\n',   Bi_r);
fprintf('Bi_z    = %.6f\n\n', Bi_z);

fprintf('--- RADIAL (Cylinder) ---\n');
fprintf('lambda1 = %.6f, A_r1 = %.6f\n', lambda1, A_r1);
fprintf('lambda2 = %.6f, A_r2 = %.6f\n', lambda2, A_r2);
fprintf('lambda3 = %.6f, A_r3 = %.6f\n\n', lambda3, A_r3);

fprintf('--- AXIAL (Plane Wall) ---\n');
fprintf('mu1     = %.6f, A_z1 = %.6f\n', mu1, A_z1);
fprintf('mu2     = %.6f, A_z2 = %.6f\n', mu2, A_z2);
fprintf('mu3     = %.6f, A_z3 = %.6f\n\n', mu3, A_z3);

% At t=0, the approximation is the product of the sums of the A coefficients
theta_0 = (A_r1 + A_r2 + A_r3) * (A_z1 + A_z2 + A_z3);
fprintf('theta(0)= %.6f (converging closely to 1.0)\n', theta_0);

Fo_r     = alpha * t_exp / R^2;
Fo_z     = alpha * t_exp / (H/2)^2;

% Sum the first three terms for both the infinite cylinder and infinite plane wall
theta_r = (A_r1 * exp(-lambda1^2 * Fo_r)) + ...
          (A_r2 * exp(-lambda2^2 * Fo_r)) + ...
          (A_r3 * exp(-lambda3^2 * Fo_r));

theta_z = (A_z1 * exp(-mu1^2 * Fo_z)) + ...
          (A_z2 * exp(-mu2^2 * Fo_z)) + ...
          (A_z3 * exp(-mu3^2 * Fo_z));

% 2D product solution
theta_th = theta_r .* theta_z;

T_th     = T_inf + theta_th * (T_i - T_inf);
theta_exp = (T_exp - T_inf) / (T_i - T_inf);

figure;
plot(t_exp, T_exp_C,       'ro', 'MarkerSize', 3, 'DisplayName', 'Experimental'); hold on;
plot(t_exp, T_th - 273.15, 'b-', 'LineWidth',  2, 'DisplayName', 'Theoretical (3-term)');
xlabel('Time (s)'); ylabel('Temperature (°C)');
title('Short Cylinder — Centre Temperature (3-term)');
legend; grid on;

figure;
plot(t_exp, theta_exp, 'ro', 'MarkerSize', 3, 'DisplayName', '\theta_{exp}'); hold on;
plot(t_exp, theta_th,  'b-', 'LineWidth',  2, 'DisplayName', '\theta_{theory} (3-term)');
xlabel('Time (s)'); ylabel('\theta');
title('\theta vs Time (3-term)');
legend; grid on;
