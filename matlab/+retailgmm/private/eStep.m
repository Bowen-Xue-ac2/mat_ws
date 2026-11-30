function [posterior, logDensity] = eStep(model, X)
%ESTEP Evaluate mixture density and posterior in log space.

[nComponents, nFeatures] = size(model.Means);
logJoint = zeros(size(X, 1), nComponents);
normalizer = nFeatures * log(2 * pi);
if model.CovarianceType == "tied"
    [sharedFactor, sharedLogDet] = factorCovariance(model.Covariances);
end

for k = 1:nComponents
    centered = X - model.Means(k, :);
    switch model.CovarianceType
        case "full"
            [factor, logDet] = factorCovariance(model.Covariances(:, :, k));
            whitened = centered / factor;
        case "tied"
            whitened = centered / sharedFactor;
            logDet = sharedLogDet;
        otherwise
            variance = model.Covariances(k, :);
            if any(~isfinite(variance) | variance <= 0)
                invalidCovariance
            end
            whitened = centered ./ sqrt(variance);
            logDet = sum(log(variance));
            if model.CovarianceType == "spherical"
                logDet = nFeatures * logDet;
            end
    end
    logJoint(:, k) = log(model.Weights(k)) - ...
        0.5 * (normalizer + logDet + sum(whitened .^ 2, 2));
end

rowMax = max(logJoint, [], 2);
if any(~isfinite(rowMax))
    error("retailgmm:NonfiniteDensity", ...
        "The mixture density could not be represented for some rows. Check the feature scale.");
end
scaled = exp(logJoint - rowMax);
rowSum = sum(scaled, 2);
logDensity = rowMax + log(rowSum);
posterior = scaled ./ rowSum;
end

function [factor, logDet] = factorCovariance(covariance)
if any(~isfinite(covariance), "all")
    invalidCovariance
end
[factor, flag] = chol(covariance);
if flag ~= 0
    invalidCovariance
end
logDet = 2 * sum(log(diag(factor)));
end

function invalidCovariance
error("retailgmm:InvalidCovariance", ...
    "A covariance is not positive definite. Check feature scale, raise Regularization, or use fewer components.");
end
