function [posterior, density] = predict_retail_gmm(X, kind, weights, means, covariances)
%PREDICT_RETAIL_GMM Evaluate fitted MATLAB parameters across the Engine boundary.
model = struct("CovarianceType", string(kind), "Weights", weights, "Means", means, ...
    "Covariances", covariances);
[~, posterior, density] = retailgmm.predict(model, X);
end
