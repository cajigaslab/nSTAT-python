function capture_point_process_decoders()
%CAPTURE_POINT_PROCESS_DECODERS  Gold fixture: the PPAF and PPHF decoders on
% models that the older fixtures do not cover.
%
% The older decoder fixtures use one or two states of similar scale, CIFs
% that are linear in the state, and no reach target.  Five faults of the
% Python port passed them (nSTAT-python PRs #282, #284, #285, #286, #287).
%
% Reproduces: tests/parity/fixtures/matlab_gold/point_process_decoders.mat
%
% Needs the nSTAT version with the corrected reach-target equations
% (cajigaslab/nSTAT#145), the Symbolic Math Toolbox (CIF), and the
% environment variable NSTAT_MATLAB_PATH with the path of that checkout.
%
% Groups of cases (the first part of the field names; rng(42) inputs):
%   reach     six states of very different scale (position, velocity and
%             acceleration in two dimensions at 1 ms), eight binomial cells.
%             The hybrid filter with linear terms has a hold model with two
%             states and a movement model with six.
%   goal      two states, six Poisson cells, and a target for the last step
%   goalvar   as goal, with an A and a Q that change in every step
%   goalone   as goal, but only the second hybrid model has a target
%   place     twelve place cells with tilted elliptic fields, Poisson
%   placebin  as place, binomial
%   placegoal as place, with a target for the last step
%   burst     three active and five nearly silent cells that all spike in
%             one bin, so the likelihood of every hybrid model is 0 there
%   hist      three binomial cells with spike history
%
% Decoders (the second part of the field names) and their outputs:
%   pdfl  PPAF.PPDecodeFilterLinear      x_p, W_p, x_u, W_u
%   pdf   PPAF.PPDecodeFilter            x_p, W_p, x_u, W_u
%   fis   PPAF.PP_fixedIntervalSmoother  x_p, W_p, x_u, W_u (of the lag)
%   hfl   PPHF.PPHybridFilterLinear      S, X, W, MU, pN
%   hf    PPHF.PPHybridFilter            S, X, W, MU, pN
% For example goal_hf_X holds the state estimate of PPHybridFilter in goal.
% All other fields hold the inputs, see the code.
%
% The place fields are CIF objects with the derivatives of a log-intensity
% that is quadratic in the state, because CIF only accepts plain variable
% names.  With a log-linear intensity CIF derives everything itself.
%
% At the end the script prints three known faults of the MATLAB source.  They
% are not stored, because nSTAT-python does not copy them.

matlabRepo = getenv('NSTAT_MATLAB_PATH');
if isempty(matlabRepo)
    error('capture:noMatlabPath', 'Set NSTAT_MATLAB_PATH to the MATLAB nSTAT checkout.');
end
here = fileparts(mfilename('fullpath'));
outMat = fullfile(here, '..', '..', '..', 'tests', 'parity', 'fixtures', ...
                  'matlab_gold', 'point_process_decoders.mat');
addpath(matlabRepo);
addpath(genpath(fullfile(matlabRepo, 'libraries')));
if ~exist(fullfile(matlabRepo, '+nstat', '+decoding', '+internal', 'reachTargetTerms.m'), 'file')
    error('capture:oldMatlabSource', ...
          'This nSTAT checkout still has the old reach-target equations (see cajigaslab/nSTAT#145).');
end

rng(42);
out = struct();

% --- reach: six states of very different scale ---------------------------
c = struct('fitType', 'binomial', 'delta', 0.001, 'lags', 4);
dt = c.delta;
c.A = eye(6) + diag(dt*ones(4,1), 2) + diag(dt^2/2*ones(2,1), 4);
c.Q = diag([1e-10 1e-10 1e-6 1e-6 0.1 0.1]);
c.x0 = zeros(6,1);
c.Pi0 = diag([1e-6 1e-6 1e-3 1e-3 1 1]);
c.mu = log(0.1) + 0.5*randn(8,1);
c.beta = diag([20 20 5 5 0.2 0.2])*randn(6,8);
c.dN = drawSpikes(c.fitType, c.mu + c.beta'*samplePath(c.A, c.Q, c.x0, 60));
c.A_hold = eye(2);
c.Q_hold = 1e-10*eye(2);
c.A_slow = eye(6);
c.Q_slow = c.Q/100;
c.p_ij = [0.998 0.002; 0.001 0.999];
c.Mu0 = [0.5; 0.5];
cells = linearCells(c.mu, c.beta, c.fitType);
c.pdfl = adaptive(@nstat.decoding.PPAF.PPDecodeFilterLinear, ...
    c.A, c.Q, c.dN, c.mu, c.beta, c.fitType, dt, [], [], c.x0, c.Pi0);
c.fis = adaptive(@nstat.decoding.PPAF.PP_fixedIntervalSmoother, ...
    c.A, c.Q, c.dN, c.lags, c.mu, c.beta, c.fitType, dt, [], [], c.x0, c.Pi0);
c.pdf = adaptive(@nstat.decoding.PPAF.PPDecodeFilter, ...
    c.A, c.Q, c.Pi0, c.dN, cells, dt, c.x0, c.Pi0, [], [], 0, []);
c.hfl = hybrid(@nstat.decoding.PPHF.PPHybridFilterLinear, ...
    {c.A_hold, c.A}, {c.Q_hold, c.Q}, c.p_ij, c.Mu0, c.dN, c.mu, c.beta, c.fitType, dt, [], [], ...
    {c.x0(1:2), c.x0}, {c.Pi0(1:2,1:2), c.Pi0});
c.hf = hybrid(@nstat.decoding.PPHF.PPHybridFilter, ...
    {c.A_slow, c.A}, {c.Q_slow, c.Q}, c.p_ij, c.Mu0, c.dN, cells, dt, {c.x0, c.x0}, {c.Pi0, c.Pi0});
out = store(out, 'reach', c);

% --- goal, goalvar, goalone: a target for the last step ------------------
N = 50;
c = struct('fitType', 'poisson', 'delta', 0.01);
dt = c.delta;
c.A = [1 dt; 0 0.95];
c.Q = diag([1e-4 0.05]);
c.A2 = [1 dt; 0 0.9];
c.Q2 = 2*c.Q;
c.x0 = [0; 0];
c.Pi0 = 0.1*eye(2);
c.yT = [1; 0];
c.PiT = 1e-4*eye(2);
c.mu = -2 + 0.3*randn(6,1);
c.beta = [randn(1,6); 0.4*randn(1,6)];
c.dN = drawSpikes(c.fitType, c.mu + c.beta'*samplePath(c.A, c.Q, c.x0, N));
c.p_ij = [0.98 0.02; 0.02 0.98];
c.Mu0 = [0.5; 0.5];
cells = symbolicCells(c.mu, c.beta, c.fitType);
goal = decodeTowardTarget(c, cells, {c.yT, c.yT}, {c.PiT, c.PiT});
out = store(out, 'goal', goal);

v = c;
v.A = repmat(c.A, [1 1 N]) + 0.03*randn(2,2,N);
v.Q = repmat(c.Q, [1 1 N]).*repmat(reshape(exp(randn(1,N)), 1, 1, N), [2 2 1]);
v.A2 = repmat(c.A2, [1 1 N]) + 0.03*randn(2,2,N);
v.Q2 = 2*v.Q;
out = store(out, 'goalvar', decodeTowardTarget(v, cells, {c.yT, c.yT}, {c.PiT, c.PiT}));

one = decodeTowardTarget(c, cells, {[], c.yT}, {[], c.PiT});
out = store(out, 'goalone', struct('hfl', one.hfl, 'hf', one.hf));

% --- place, placebin, placegoal: tilted elliptic place fields ------------
c = struct('fitType', 'poisson', 'delta', 0.005);
dt = c.delta;
c.A = eye(2);
c.Q = 2e-3*eye(2);
c.Q_slow = c.Q/50;
c.x0 = [0; 0];
c.Pi0 = 0.01*eye(2);
c.p_ij = [0.98 0.02; 0.02 0.98];
c.Mu0 = [0.5; 0.5];
c.b = zeros(12,6);                      % coefficients of 1, x, y, x^2, y^2, x*y
for k = 1:12
    centre = 2*rand(2,1) - 1;
    angle = pi*rand;
    R = [cos(angle) -sin(angle); sin(angle) cos(angle)];
    P = R*diag([0.35 0.6].^-2)*R';
    c.b(k,:) = [log(0.3) - centre'*P*centre/2, (P*centre)', -P(1,1)/2, -P(2,2)/2, -P(1,2)];
end
track = samplePath(c.A, c.Q, c.x0, 80);
x = track(1,:); y = track(2,:);
eta = c.b*[ones(size(x)); x; y; x.^2; y.^2; x.*y];
target = track(:,end);
for fitType = {'poisson', 'binomial'}
    p = c;
    p.fitType = fitType{1};
    p.dN = drawSpikes(p.fitType, eta);
    cells = placeCells(p.b, p.fitType);
    p.pdf = adaptive(@nstat.decoding.PPAF.PPDecodeFilter, ...
        p.A, p.Q, p.Pi0, p.dN, cells, dt, p.x0, p.Pi0, [], [], 0, []);
    p.hf = hybrid(@nstat.decoding.PPHF.PPHybridFilter, ...
        {p.A, p.A}, {p.Q_slow, p.Q}, p.p_ij, p.Mu0, p.dN, cells, dt, {p.x0, p.x0}, {p.Pi0, p.Pi0});
    if strcmp(p.fitType, 'binomial')
        out = store(out, 'placebin', struct('dN', p.dN, 'pdf', p.pdf, 'hf', p.hf));
        continue
    end
    out = store(out, 'place', p);
    g = struct('yT', target, 'PiT', 1e-4*eye(2));
    g.pdf = adaptive(@nstat.decoding.PPAF.PPDecodeFilter, ...
        p.A, p.Q, p.Pi0, p.dN, cells, dt, p.x0, p.Pi0, g.yT, g.PiT, 0, []);
    g.hf = hybrid(@nstat.decoding.PPHF.PPHybridFilter, ...
        {p.A, p.A}, {p.Q_slow, p.Q}, p.p_ij, p.Mu0, p.dN, cells, dt, {p.x0, p.x0}, {p.Pi0, p.Pi0}, ...
        {g.yT, g.yT}, {g.PiT, g.PiT});
    out = store(out, 'placegoal', g);
end

% --- burst: one bin in which every likelihood underflows -----------------
c = struct('fitType', 'poisson', 'delta', 0.001);
dt = c.delta;
c.A = [1 dt; 0 0.99];
c.Q = diag([1e-6 1e-3]);
c.Q2 = 10*c.Q;
c.x0 = [0; 0];
c.Pi0 = diag([1e-3 1e-2]);
c.p_ij = [0.98 0.02; 0.02 0.98];
c.Mu0 = [0.5; 0.5];
c.mu = [-1.6; -1.4; -1.8; -160*ones(5,1)];
c.beta = [randn(1,8); randn(1,8)];
c.dN = [drawSpikes(c.fitType, repmat(c.mu(1:3), 1, 25)); zeros(5,25)];
c.dN(:,12) = 1;
cells = linearCells(c.mu, c.beta, c.fitType);
c.hfl = hybrid(@nstat.decoding.PPHF.PPHybridFilterLinear, ...
    {c.A, c.A}, {c.Q, c.Q2}, c.p_ij, c.Mu0, c.dN, c.mu, c.beta, c.fitType, dt, [], [], ...
    {c.x0, c.x0}, {c.Pi0, c.Pi0});
c.hf = hybrid(@nstat.decoding.PPHF.PPHybridFilter, ...
    {c.A, c.A}, {c.Q, c.Q2}, c.p_ij, c.Mu0, c.dN, cells, dt, {c.x0, c.x0}, {c.Pi0, c.Pi0});
assert(isequal(c.hfl.pN(:,12), c.hfl.pN(:,11)), 'the likelihoods of the burst bin must underflow');
out = store(out, 'burst', c);

% --- hist: CIF objects with spike history --------------------------------
N = 80;
c = struct('fitType', 'binomial', 'delta', 0.01, 'windowTimes', [0 0.01 0.03 0.06]);
dt = c.delta;
c.A = [1 dt; 0 0.95];
c.Q = diag([1e-4 0.05]);
c.Q2 = c.Q/20;
c.x0 = [0; 0];
c.Pi0 = 0.1*eye(2);
c.p_ij = [0.98 0.02; 0.02 0.98];
c.Mu0 = [0.5; 0.5];
c.mu = -1 + 0.3*randn(3,1);
c.beta = [randn(1,3); 0.4*randn(1,3)];
c.gamma = -1 + randn(3,3);
c.dN = drawSpikes(c.fitType, c.mu + c.beta'*samplePath(c.A, c.Q, c.x0, N));
cells = cell(3,1);
bareCells = cell(3,1);
for k = 1:3
    nst = nspikeTrain((find(c.dN(k,:) == 1) - 1)*dt);
    nst.setMinTime(0);
    nst.setMaxTime((N-1)*dt);
    nst = nst.resample(1/dt);
    args = {[c.mu(k) c.beta(:,k)'], {'one','x','v'}, {'x','v'}, c.fitType, c.gamma(:,k), c.windowTimes};
    cells{k} = CIF(args{:}, nst);
    bareCells{k} = CIF(args{:});
end
c.pdf = adaptive(@nstat.decoding.PPAF.PPDecodeFilter, ...
    c.A, c.Q, c.Pi0, c.dN, cells, dt, c.x0, c.Pi0, [], [], 0, []);
c.pdfl = adaptive(@nstat.decoding.PPAF.PPDecodeFilterLinear, ...
    c.A, c.Q, c.dN, c.mu, c.beta, c.fitType, dt, c.gamma, c.windowTimes, c.x0, c.Pi0);
c.hf = hybrid(@nstat.decoding.PPHF.PPHybridFilter, ...
    {c.A, c.A}, {c.Q, c.Q2}, c.p_ij, c.Mu0, c.dN, cells, dt, {c.x0, c.x0}, {c.Pi0, c.Pi0});
fprintf('  hist: PPDecodeFilter and PPDecodeFilterLinear differ by at most %g\n', ...
        max(abs(c.pdf.x_u(:) - c.pdfl.x_u(:))));
out = store(out, 'hist', c);

% --- source ---------------------------------------------------------------
out.matlab_version = version;
[status, sha] = system(['git -C "' matlabRepo '" rev-parse HEAD']);
if status ~= 0
    sha = 'unknown commit';
end
out.matlab_source_note = ['cajigaslab/nSTAT@' strtrim(sha)];
save(outMat, '-struct', 'out', '-v7');
info = dir(outMat);
fprintf('Saved gold fixture: %s (%.0f kB)\n', outMat, info.bytes/1024);

% --- known faults, printed only --------------------------------------------
fprintf('Known faults of the MATLAB source (not stored):\n');
[~, ~, ~, ~, x_uT] = nstat.decoding.PPAF.PPDecodeFilterLinear(goal.A, goal.Q, goal.dN, goal.mu, goal.beta, ...
    goal.fitType, goal.delta, [], [], goal.x0, goal.Pi0, goal.yT, [], 1);
fprintf('  estimateTarget = 1 moves the target estimate by at most %g\n', ...
        max(max(abs(x_uT - repmat(goal.yT, 1, size(x_uT,2))))));
[~, W_p] = nstat.decoding.PPAF.PPDecodeFilter(c.A, c.Q, c.Pi0, c.dN, cells, dt, c.x0, c.Pi0);
fprintf('  PPDecodeFilter with 8 arguments ignores Pi0: %d\n', isequal(W_p(:,:,1), c.Q));
try
    [~, ~, x_u] = nstat.decoding.PPAF.PPDecodeFilter( ...
        c.A, c.Q, c.Pi0, c.dN, bareCells, dt, c.x0, c.Pi0, [], [], 0, []);
    fprintf('  CIFs with history but without a spike train change the estimate by up to %g\n', ...
            max(abs(x_u(:) - c.pdf.x_u(:))));
catch err
    fprintf('  CIFs with history but without a spike train stop with: %s\n', err.message);
end
end

function out = store(out, name, c)
% Add the case c to the fixture as fields <name>_<field>[_<output>].
fields = fieldnames(c);
for i = 1:numel(fields)
    value = c.(fields{i});
    if isstruct(value)
        out = store(out, [name '_' fields{i}], value);
    else
        out.([name '_' fields{i}]) = value;
    end
end
if isfield(c, 'dN')
    fprintf('  %s: %d steps, spikes per cell %s\n', name, size(c.dN,2), mat2str(sum(c.dN,2)'));
end
end

function r = adaptive(decoder, varargin)
r = struct();
[r.x_p, r.W_p, r.x_u, r.W_u] = decoder(varargin{:});
end

function r = hybrid(decoder, varargin)
r = struct();
[r.S, r.X, r.W, r.MU, ~, ~, r.pN] = decoder(varargin{:});
end

function c = decodeTowardTarget(c, cells, yT, PiT)
% All four decoders toward the target.  The hybrid filters have two models.
dt = c.delta;
c.pdfl = adaptive(@nstat.decoding.PPAF.PPDecodeFilterLinear, ...
    c.A, c.Q, c.dN, c.mu, c.beta, c.fitType, dt, [], [], c.x0, c.Pi0, c.yT, c.PiT, 0);
c.pdf = adaptive(@nstat.decoding.PPAF.PPDecodeFilter, ...
    c.A, c.Q, c.Pi0, c.dN, cells, dt, c.x0, c.Pi0, c.yT, c.PiT, 0, []);
c.hfl = hybrid(@nstat.decoding.PPHF.PPHybridFilterLinear, ...
    {c.A, c.A2}, {c.Q, c.Q2}, c.p_ij, c.Mu0, c.dN, c.mu, c.beta, c.fitType, dt, [], [], ...
    {c.x0, c.x0}, {c.Pi0, c.Pi0}, yT, PiT);
c.hf = hybrid(@nstat.decoding.PPHF.PPHybridFilter, ...
    {c.A, c.A2}, {c.Q, c.Q2}, c.p_ij, c.Mu0, c.dN, cells, dt, {c.x0, c.x0}, {c.Pi0, c.Pi0}, yT, PiT);
end

function x = samplePath(A, Q, x0, N)
x = zeros(numel(x0), N);
xPrev = x0;
for n = 1:N
    xPrev = A*xPrev + chol(Q, 'lower')*randn(numel(x0), 1);
    x(:,n) = xPrev;
end
end

function dN = drawSpikes(fitType, eta)
p = exp(eta);
if strcmp(fitType, 'binomial')
    p = p./(1 + p);
end
dN = double(rand(size(p)) < p);
end

function cells = linearCells(mu, beta, fitType)
names = arrayfun(@(k) sprintf('x%d', k), 1:size(beta,1), 'UniformOutput', false);
cells = cell(numel(mu), 1);
for k = 1:numel(mu)
    cells{k} = LinearCIF([mu(k) beta(:,k)'], [{'one'} names], names, fitType);
end
end

function cells = symbolicCells(mu, beta, fitType)
cells = cell(numel(mu), 1);
for k = 1:numel(mu)
    cells{k} = CIF([mu(k) beta(:,k)'], {'one','x','v'}, {'x','v'}, fitType);
end
end

function cells = placeCells(b, fitType)
% log-intensity (Poisson) or logit (binomial) with slope g and curvature H.
cells = cell(size(b,1), 1);
for k = 1:size(b,1)
    q = b(k,:);
    eta = @(x,y) q(1) + q(2)*x + q(3)*y + q(4)*x^2 + q(5)*y^2 + q(6)*x*y;
    g = @(x,y) [q(2) + 2*q(4)*x + q(6)*y, q(3) + 2*q(5)*y + q(6)*x];
    H = [2*q(4) q(6); q(6) 2*q(5)];
    cif = CIF(q(1:3), {'one','x','y'}, {'x','y'}, fitType);
    if strcmp(fitType, 'poisson')
        L = @(x,y) exp(eta(x,y));
        cif.gradientFunction = @(one,x,y) L(x,y)*g(x,y);
        cif.gradientLogFunction = @(one,x,y) g(x,y);
        cif.jacobianFunction = @(one,x,y) L(x,y)*(g(x,y)'*g(x,y) + H);
        cif.jacobianLogFunction = @(one,x,y) H;
    else
        L = @(x,y) 1/(1 + exp(-eta(x,y)));
        cif.gradientFunction = @(one,x,y) L(x,y)*(1 - L(x,y))*g(x,y);
        cif.gradientLogFunction = @(one,x,y) (1 - L(x,y))*g(x,y);
        cif.jacobianFunction = @(one,x,y) L(x,y)*(1 - L(x,y))*((1 - 2*L(x,y))*(g(x,y)'*g(x,y)) + H);
        cif.jacobianLogFunction = @(one,x,y) (1 - L(x,y))*H - L(x,y)*(1 - L(x,y))*(g(x,y)'*g(x,y));
    end
    cif.lambdaDeltaFunction = @(one,x,y) L(x,y);
    cells{k} = cif;
end
end
