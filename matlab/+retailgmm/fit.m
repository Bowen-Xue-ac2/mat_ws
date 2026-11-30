function model = fit(X, nComponents, options)
%FIT Fit a Gaussian mixture by expectation maximization.
%   Rows of X are observations. See retailgmm.predict for membership probabilities.

arguments
    X {mustBeNumeric, mustBeReal, mustBeFinite}
    nComponents (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive}
    options.CovarianceType (1,1) string {mustBeMember(options.CovarianceType, ...
        ["full", "tied", "diag", "spherical"])} = "full"
    options.InitMethod (1,1) string {mustBeMember(options.InitMethod, ...
        ["kmeans", "random", "random_from_data", "k-means++"])} = "kmeans"
    options.NumStarts (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive} = 1
    options.MaxIterations (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive} = 100
    options.Tolerance (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeNonnegative} = 1e-3
    options.Regularization (1,1) {mustBeNumeric, mustBeReal, mustBeFinite, mustBeNonnegative} = 1e-6
    options.Seed (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, ...
        mustBeNonnegative, mustBeLessThan(options.Seed, 4294967296)} = 0
    options.InitialModel (1,1) struct = struct()
end

if ~ismatrix(X) || issparse(X) || isempty(X) || size(X, 1) < max(2, nComponents)
    error("retailgmm:InvalidTrainingData", ...
        "X must be a dense matrix with features in columns and at least max(2, nComponents) rows.");
end
X = double(X);
nComponents = double(nComponents);
covarianceType = options.CovarianceType;
regularization = double(options.Regularization);
useInitialModel = ~isempty(fieldnames(options.InitialModel));

if useInitialModel
    initial = validateModel(options.InitialModel, size(X, 2));
    if size(initial.Means, 1) ~= nComponents || initial.CovarianceType ~= covarianceType ...
            || options.NumStarts ~= 1
        error("retailgmm:InvalidInitialModel", ...
            "InitialModel must match the component count and covariance type, and requires NumStarts=1.");
    end
else
    stream = RandStream("mt19937ar", Seed=options.Seed);
end

bestLowerBound = -Inf;
for start = 1:options.NumStarts
    if useInitialModel
        candidate = initial;
    else
        resp = initialResponsibilities(X, nComponents, options.InitMethod, stream);
        candidate = estimateParameters(X, resp, covarianceType, regularization);
        % scikit-learn initializes weights with counts divided by sample size.
        candidate.Weights = (sum(resp, 1).' + 10 * eps) / size(X, 1);
    end

    history = zeros(options.MaxIterations, 1);
    previousBound = -Inf;
    converged = false;
    for iteration = 1:options.MaxIterations
        [resp, logDensity] = eStep(candidate, X);
        lowerBound = mean(logDensity);
        history(iteration) = lowerBound;
        candidate = estimateParameters(X, resp, covarianceType, regularization);
        if abs(lowerBound - previousBound) < options.Tolerance
            converged = true;
            break
        end
        previousBound = lowerBound;
    end

    if lowerBound > bestLowerBound
        bestLowerBound = lowerBound;
        model = candidate;
        model.Converged = converged;
        model.NumIterations = iteration;
        model.LowerBoundHistory = history(1:iteration);
    end
end

% Score the returned parameters after the last M-step, as predict does.
[~, logDensity] = eStep(model, X);
model.MeanLogLikelihood = mean(logDensity);
end

function model = estimateParameters(X, resp, covarianceType, regularization)
[~, nFeatures] = size(X);
nComponents = size(resp, 2);
counts = sum(resp, 1).' + 10 * eps;
means = (resp.' * X) ./ counts;

switch covarianceType
    case "full"
        covariances = zeros(nFeatures, nFeatures, nComponents);
        for k = 1:nComponents
            centered = X - means(k, :);
            covariance = centered.' * (resp(:, k) .* centered) / counts(k);
            covariances(:, :, k) = (covariance + covariance.') / 2 + ...
                regularization * eye(nFeatures);
        end
    case "tied"
        % The unweighted Gram matrix matches scikit-learn's tied initializer.
        centered = X;
        covarianceMeans = means;
        if all(sum(resp, 2) > 0)
            % With normalized rows, translation leaves the covariance unchanged.
            centered = X - mean(X, 1);
            covarianceMeans = (resp.' * centered) ./ counts;
        end
        covariance = (centered.' * centered - ...
            covarianceMeans.' * (counts .* covarianceMeans)) / sum(counts);
        covariances = (covariance + covariance.') / 2 + regularization * eye(nFeatures);
    otherwise
        variances = zeros(nComponents, nFeatures);
        for k = 1:nComponents
            centered = X - means(k, :);
            variances(k, :) = (resp(:, k).' * (centered .^ 2)) / counts(k);
        end
        covariances = variances + regularization;
        if covarianceType == "spherical"
            covariances = mean(covariances, 2);
        end
end

model = struct("CovarianceType", covarianceType, "Weights", counts / sum(counts), ...
    "Means", means, "Covariances", covariances);
end

function resp = initialResponsibilities(X, nComponents, method, stream)
nSamples = size(X, 1);
if nComponents == 1 && any(method == ["kmeans", "random"])
    resp = ones(nSamples, 1);
    return
end

resp = zeros(nSamples, nComponents);
switch method
    case "kmeans"
        if isempty(which("kmeans"))
            error("retailgmm:MissingKMeans", ...
                "InitMethod kmeans requires kmeans. Choose another initializer to use base MATLAB.");
        end
        indices = plusPlusSeeds(X, nComponents, stream);
        labels = kmeans(X, nComponents, "Start", X(indices, :), "Replicates", 1, ...
            "MaxIter", 300, "EmptyAction", "singleton", "OnlinePhase", "off");
        resp(sub2ind(size(resp), (1:nSamples).', labels)) = 1;
    case "random"
        resp = rand(stream, nSamples, nComponents);
        resp = resp ./ sum(resp, 2);
    otherwise
        if method == "random_from_data"
            indices = randperm(stream, nSamples, nComponents);
        else
            indices = plusPlusSeeds(X, nComponents, stream);
        end
        resp(sub2ind(size(resp), indices(:), (1:nComponents).')) = 1;
end
end

function indices = plusPlusSeeds(X, nComponents, stream)
% Greedy distance-weighted seeding, with the same trial count as scikit-learn.
nSamples = size(X, 1);
indices = zeros(nComponents, 1);
indices(1) = randi(stream, nSamples);
closest = sum((X - X(indices(1), :)) .^ 2, 2);
trialCount = 2 + floor(log(nComponents));
for k = 2:nComponents
    cumulative = cumsum(closest);
    if ~isfinite(cumulative(end))
        error("retailgmm:InvalidFeatureScale", "Feature distances overflowed. Rescale the input data.");
    end
    if cumulative(end) <= 0
        unused = setdiff(1:nSamples, indices(1:k-1));
        indices(k) = unused(randi(stream, numel(unused)));
        continue
    end
    cutoffs = rand(stream, trialCount, 1) * cumulative(end);
    bestPotential = Inf;
    for trial = 1:trialCount
        index = find(cumulative > cutoffs(trial), 1, "first");
        distance = min(closest, sum((X - X(index, :)) .^ 2, 2));
        potential = sum(distance);
        if potential < bestPotential
            bestPotential = potential;
            indices(k) = index;
            bestDistance = distance;
        end
    end
    closest = bestDistance;
end
end
