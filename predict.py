import os
import re
import joblib
import shap
import numpy as np
import pandas as pd
import xgboost as xgb


BUILDING_TYPE_MAP = {
    "住宅大樓": "住宅大樓(11層含以下有電梯)",
    "華廈": "華廈(10層含以下有電梯)",
    "公寓": "公寓(5樓含以下無電梯)",
    "透天厝": "透天厝",
    "套房": "套房(1房1廳1衛)",
    "店面": "店面(店鋪)",
}

DISTRICT_ALIAS_MAP = {
    "臺東縣臺東市": "臺東縣台東市",
    "雲林縣臺西鄉": "雲林縣台西鄉",
}


def _safe_float(val, fallback):
    if val is None:
        return float(fallback)
    try:
        arr = np.asarray(val, dtype=float)
        if arr.size >= 1:
            num = float(arr.flat[0])
            if np.isfinite(num):
                return num
    except Exception:
        pass
    return float(fallback)


class HousePricePredictor:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, "xgb_mc_house_price_model.pkl")
        feature_path = os.path.join(base_dir, "model_features.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到模型檔：{model_path}")
        if not os.path.exists(feature_path):
            raise FileNotFoundError(f"❌ 找不到特徵檔：{feature_path}")

        self.raw_obj = joblib.load(model_path)
        self.model_features = list(joblib.load(feature_path))

        self.base_model = None
        self.sigma_model = None
        self.standardized_residuals = None
        self.global_residual_std = None
        self.target_transform = "none"
        self.n_mc = 2000

        self.mc_models = []
        self.model_low = None
        self.model_high = None
        self.q_score = 0.0
        self.alpha = 0.10
        self.z_value = 1.6448536269514722

        self.fixed_std = None
        self.fixed_radius = None
        self.residuals = None
        self.sample_preds = None
        self.interval_source = "未設定"

        self._parse_model_object(self.raw_obj)

        if self.base_model is None or not hasattr(self.base_model, "predict"):
            raise ValueError("❌ 模型檔中找不到可用的主預測模型（base_model）")

        self.explainer, self.base_value, self.init_shap_err = self._init_shap_explainer(
            self.base_model
        )

    @staticmethod
    def _is_predictor(obj):
        return obj is not None and hasattr(obj, "predict") and callable(obj.predict)

    def _parse_model_object(self, obj):
        if isinstance(obj, dict):
            for key in ["base_model", "model", "mean_model", "estimator", "xgb_model"]:
                if key in obj and self._is_predictor(obj[key]):
                    self.base_model = obj[key]
                    break

            if self._is_predictor(obj.get("sigma_model")):
                self.sigma_model = obj["sigma_model"]

            if "target_transform" in obj and obj["target_transform"]:
                self.target_transform = str(obj["target_transform"])

            if "n_mc" in obj and obj["n_mc"] is not None:
                self.n_mc = max(100, int(_safe_float(obj["n_mc"], 2000)))

            if "standardized_residuals_log" in obj and obj["standardized_residuals_log"] is not None:
                arr = np.asarray(obj["standardized_residuals_log"], dtype=float).ravel()
                arr = arr[np.isfinite(arr)]
                if arr.size > 0:
                    self.standardized_residuals = arr
                    self.target_transform = "log1p"

            if "global_residual_std_log" in obj and obj["global_residual_std_log"] is not None:
                val = _safe_float(obj["global_residual_std_log"], -1.0)
                if val >= 0.0:
                    self.global_residual_std = val
                    self.target_transform = "log1p"

            if self.standardized_residuals is None and "standardized_residuals" in obj and obj["standardized_residuals"] is not None:
                arr = np.asarray(obj["standardized_residuals"], dtype=float).ravel()
                arr = arr[np.isfinite(arr)]
                if arr.size > 0:
                    self.standardized_residuals = arr

            if self.global_residual_std is None and "global_residual_std" in obj and obj["global_residual_std"] is not None:
                val = _safe_float(obj["global_residual_std"], -1.0)
                if val >= 0.0:
                    self.global_residual_std = val

            if "alpha" in obj and obj["alpha"] is not None:
                a = _safe_float(obj["alpha"], 0.10)
                if 0.0 < a < 1.0:
                    self.alpha = a
                    self.z_value = (
                        1.6448536269514722
                        if abs(a - 0.10) < 1e-6
                        else 1.959963984540054
                    )

            if "z_score" in obj and obj["z_score"] is not None:
                self.z_value = _safe_float(obj["z_score"], self.z_value)

            if "q_score" in obj and obj["q_score"] is not None:
                self.q_score = _safe_float(obj["q_score"], 0.0)

            for key in [
                "mc_models",
                "models",
                "estimators",
                "ensemble_models",
                "bootstrap_models",
            ]:
                if key in obj and isinstance(obj[key], (list, tuple)):
                    valid_models = [m for m in obj[key] if self._is_predictor(m)]
                    if valid_models:
                        self.mc_models = valid_models
                        if self.base_model is None:
                            self.base_model = valid_models[0]
                        break

            if self._is_predictor(obj.get("model_low")) and self._is_predictor(
                obj.get("model_high")
            ):
                self.model_low = obj["model_low"]
                self.model_high = obj["model_high"]

            for key in ["std", "sigma", "mc_std", "pred_std", "uncertainty", "rmse", "mae"]:
                if key in obj and obj[key] is not None:
                    val = _safe_float(obj[key], -1.0)
                    if val >= 0.0:
                        self.fixed_std = val
                        self.interval_source = f"模型標準差（{key}）"
                        break

            for key in [
                "radius",
                "margin",
                "ci_radius",
                "half_width",
                "q90",
                "q_90",
                "interval_half_width",
            ]:
                if key in obj and obj[key] is not None:
                    val = _safe_float(obj[key], -1.0)
                    if val >= 0.0:
                        self.fixed_radius = val
                        self.interval_source = f"區間半徑（{key}）"
                        break

            for key in [
                "residuals",
                "errors",
                "val_residuals",
                "test_residuals",
                "abs_errors",
            ]:
                if key in obj and obj[key] is not None:
                    try:
                        arr = np.asarray(obj[key], dtype=float).ravel()
                        arr = arr[np.isfinite(arr)]
                        if arr.size > 0:
                            self.residuals = arr
                            self.interval_source = f"殘差分布（{key}）"
                            break
                    except Exception:
                        pass

            for key in [
                "mc_preds",
                "mc_samples",
                "samples",
                "preds_samples",
                "posterior_samples",
            ]:
                if key in obj and obj[key] is not None:
                    try:
                        arr = np.asarray(obj[key], dtype=float).ravel()
                        arr = arr[np.isfinite(arr)]
                        if arr.size >= 2:
                            self.sample_preds = arr
                            self.interval_source = f"抽樣預測分佈（{key}）"
                            break
                    except Exception:
                        pass

            if (
                self.sigma_model is not None
                and self.standardized_residuals is not None
                and self.global_residual_std is not None
            ):
                self.interval_source = (
                    f"蒙地卡羅殘差模擬（N={self.n_mc}，{'log1p' if self.target_transform == 'log1p' else '線性'}）"
                )
            elif self.mc_models:
                self.interval_source = f"MC 集成模型（共 {len(self.mc_models)} 組）"
            elif self.model_low is not None and self.model_high is not None:
                self.interval_source = "CQR 分位數模型"

        elif isinstance(obj, (list, tuple)):
            valid_models = [m for m in obj if self._is_predictor(m)]
            if valid_models:
                self.mc_models = valid_models
                self.base_model = valid_models[0]
                self.interval_source = f"MC 模型清單（共 {len(valid_models)} 組）"
        elif self._is_predictor(obj):
            self.base_model = obj

    @staticmethod
    def _parse_base_value(expected_value):
        squeezed = np.squeeze(expected_value)
        if isinstance(squeezed, np.ndarray):
            squeezed = squeezed.item() if squeezed.size == 1 else squeezed.flat[0]
        if isinstance(squeezed, (bytes, str)):
            text = squeezed.decode("utf-8") if isinstance(squeezed, bytes) else squeezed
            match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
            if match:
                return float(match.group(0))
        return float(squeezed)

    def _init_shap_explainer(self, model):
        errors = []
        try:
            explainer = shap.TreeExplainer(model)
            base_val = self._parse_base_value(explainer.expected_value)
            return explainer, base_val, ""
        except Exception as e1:
            errors.append(f"TreeExplainer(model): {type(e1).__name__}: {e1}")

        try:
            booster = model.get_booster() if hasattr(model, "get_booster") else model
            explainer = shap.TreeExplainer(booster)
            base_val = self._parse_base_value(explainer.expected_value)
            return explainer, base_val, ""
        except Exception as e2:
            errors.append(f"TreeExplainer(booster): {type(e2).__name__}: {e2}")

        return None, 0.0, " | ".join(errors)

    def _get_shap_or_contrib(self, X, fallback_pred):
        X_num = X.astype(np.float32)

        if self.explainer is not None:
            try:
                sv = self.explainer(X_num)
                vals = np.asarray(sv.values, dtype=float)
                if vals.ndim == 2:
                    vals = vals[0]
                elif vals.ndim == 3:
                    vals = vals[0, :, 0]
                if vals.shape[0] == X_num.shape[1]:
                    return vals, _safe_float(self.base_value, fallback_pred), ""
            except Exception as e_call:
                shap_err = f"explainer(X): {type(e_call).__name__}: {e_call}"
            else:
                shap_err = "shap_values 形狀與特徵數不符"
        else:
            shap_err = self.init_shap_err or "TreeExplainer 未初始化成功"

        try:
            booster = (
                self.base_model.get_booster()
                if hasattr(self.base_model, "get_booster")
                else (self.base_model if isinstance(self.base_model, xgb.Booster) else None)
            )
            if booster is not None:
                dmat = xgb.DMatrix(X_num, feature_names=list(X_num.columns))
                contribs = booster.predict(dmat, pred_contribs=True)
                contribs = np.asarray(contribs, dtype=float)[0]
                feat_contribs = contribs[:-1]
                bias_val = float(contribs[-1])
                if feat_contribs.shape[0] == X_num.shape[1]:
                    return feat_contribs, bias_val, ""
        except Exception as e_xgb:
            return None, fallback_pred, f"{shap_err} | pred_contribs: {type(e_xgb).__name__}: {e_xgb}"

        return None, fallback_pred, shap_err

    def _normalize_case(self, case_dict):
        normalized = dict(case_dict)
        if "district" in normalized and normalized["district"] in DISTRICT_ALIAS_MAP:
            normalized["district"] = DISTRICT_ALIAS_MAP[normalized["district"]]
        if "building_type" in normalized and normalized["building_type"] in BUILDING_TYPE_MAP:
            normalized["building_type"] = BUILDING_TYPE_MAP[normalized["building_type"]]

        for cat_key, prefix in [
            ("district", "district_"),
            ("building_type", "building_type_"),
            ("main_use", "main_use_"),
        ]:
            val = normalized.get(cat_key)
            if val is not None:
                exact_col = f"{prefix}{val}"
                other_col = f"{prefix}其他"
                if exact_col not in self.model_features and other_col in self.model_features:
                    normalized[cat_key] = "其他"

        return normalized

    def _align_features(self, case_dict):
        cleaned = self._normalize_case(case_dict)
        df = pd.DataFrame([cleaned])
        df = pd.get_dummies(df)

        missing_cols = {col: 0 for col in self.model_features if col not in df.columns}
        if missing_cols:
            missing_df = pd.DataFrame(missing_cols, index=df.index)
            df = pd.concat([df, missing_df], axis=1)

        aligned = df[self.model_features].copy()
        for col in aligned.columns:
            if aligned[col].dtype == "bool":
                aligned[col] = aligned[col].astype(int)
            else:
                aligned[col] = pd.to_numeric(aligned[col], errors="coerce").fillna(0.0)
        return aligned

    def _to_price_scale(self, val):
        if self.target_transform == "log1p":
            return max(0.0, float(np.expm1(max(val, 0.0))))
        return max(0.0, float(val))

    def _compute_90_interval(self, X, raw_pred):
        # 優先使用新版蒙地卡羅殘差模擬（sigma_model + standardized_residuals）
        if (
            self.sigma_model is not None
            and self.standardized_residuals is not None
            and self.global_residual_std is not None
        ):
            rng = np.random.default_rng(42)
            local_sigma = float(np.exp(_safe_float(self.sigma_model.predict(X)[0], 0.0)))
            effective_sigma = 0.7 * local_sigma + 0.3 * self.global_residual_std
            sampled_z = rng.choice(self.standardized_residuals, size=self.n_mc, replace=True)

            if self.target_transform == "log1p":
                sim_log = np.maximum(raw_pred + sampled_z * effective_sigma, 0.0)
                mc_prices = np.expm1(sim_log)
                pred_point = self._to_price_scale(raw_pred)
            else:
                mc_prices = np.maximum(raw_pred + sampled_z * effective_sigma, 0.0)
                pred_point = self._to_price_scale(raw_pred)

            lower = max(0.0, float(np.percentile(mc_prices, (self.alpha / 2) * 100)))
            upper = max(lower, float(np.percentile(mc_prices, (1 - self.alpha / 2) * 100)))
            mc_mean = float(np.mean(mc_prices))
            mc_std = float(np.std(mc_prices, ddof=1))
            return lower, upper, (upper - lower) / 2.0, pred_point, mc_mean, mc_std

        pred = self._to_price_scale(raw_pred)

        if self.mc_models:
            mc_vals = np.array(
                [self._to_price_scale(_safe_float(m.predict(X)[0], np.nan)) for m in self.mc_models],
                dtype=float,
            )
            mc_vals = mc_vals[np.isfinite(mc_vals)]
            if mc_vals.size >= 2:
                lower = max(0.0, float(np.percentile(mc_vals, 5)))
                upper = max(lower, float(np.percentile(mc_vals, 95)))
                return lower, upper, (upper - lower) / 2.0, pred, float(np.mean(mc_vals)), float(np.std(mc_vals, ddof=1))

        if self.sample_preds is not None and self.sample_preds.size >= 2:
            lower = max(0.0, float(np.percentile(self.sample_preds, 5)))
            upper = max(lower, float(np.percentile(self.sample_preds, 95)))
            return lower, upper, (upper - lower) / 2.0, pred, pred, float(np.std(self.sample_preds, ddof=1))

        if self.model_low is not None and self.model_high is not None:
            y_low = self._to_price_scale(_safe_float(self.model_low.predict(X)[0], raw_pred))
            y_high = self._to_price_scale(_safe_float(self.model_high.predict(X)[0], raw_pred))
            adj_low = y_low + self.q_score
            adj_high = y_high - self.q_score
            lower = max(0.0, min(adj_low, adj_high))
            upper = max(lower, max(adj_low, adj_high))
            return lower, upper, (upper - lower) / 2.0, pred, pred, (upper - lower) / (2 * max(self.z_value, 1e-6))

        if self.fixed_radius is not None:
            lower = max(0.0, pred - self.fixed_radius)
            upper = max(lower, pred + self.fixed_radius)
            return lower, upper, (upper - lower) / 2.0, pred, pred, self.fixed_radius / max(self.z_value, 1e-6)

        if self.fixed_std is not None:
            radius = self.z_value * self.fixed_std
            lower = max(0.0, pred - radius)
            upper = max(lower, pred + radius)
            return lower, upper, (upper - lower) / 2.0, pred, pred, self.fixed_std

        if self.residuals is not None and self.residuals.size > 0:
            radius = float(np.percentile(np.abs(self.residuals), 90))
            lower = max(0.0, pred - radius)
            upper = max(lower, pred + radius)
            return lower, upper, (upper - lower) / 2.0, pred, pred, float(np.std(self.residuals, ddof=1))

        radius = max(0.5, pred * 0.10)
        self.interval_source = "預設 ±10% 估算區間（模型檔未附帶區間參數）"
        lower = max(0.0, pred - radius)
        upper = max(lower, pred + radius)
        return lower, upper, (upper - lower) / 2.0, pred, pred, radius / max(self.z_value, 1e-6)

    def _feature_to_human(self, feature, value):
        if feature.startswith("district_"):
            return f"位於「{feature.replace('district_', '')}」"
        if feature.startswith("building_type_"):
            return f"建物型態為「{feature.replace('building_type_', '')}」"
        if feature.startswith("main_use_"):
            return f"主要用途為「{feature.replace('main_use_', '')}」"

        val_float = _safe_float(value, 0.0)
        human_map = {
            "building_area_sqm": f"建物總面積約 {val_float:.1f} 平方公尺（約 {val_float * 0.3025:.1f} 坪）",
            "main_area": f"主建物面積約 {val_float:.1f} 坪",
            "balcony_area": f"陽台面積約 {val_float:.1f} 坪",
            "building_age": f"屋齡約 {int(round(val_float))} 年",
            "floor": f"位於第 {int(round(val_float))} 樓",
            "total_floors": f"建物總樓層 {int(round(val_float))} 樓",
            "has_parking": "具備車位" if int(round(val_float)) == 1 else "未附車位",
            "has_elevator": "設有電梯" if int(round(val_float)) == 1 else "未設電梯",
        }
        return human_map.get(feature, feature)

    def predict(self, case_dict):
        X = self._align_features(case_dict)
        raw_pred = _safe_float(self.base_model.predict(X)[0], 0.0)

        lower_bound, upper_bound, half_width, pred, mc_mean, mc_std = self._compute_90_interval(
            X, raw_pred
        )

        pred = _safe_float(pred, 0.0)
        default_radius = max(0.5, pred * 0.10)
        lower_bound = _safe_float(lower_bound, max(0.0, pred - default_radius))
        upper_bound = _safe_float(upper_bound, max(lower_bound, pred + default_radius))
        if upper_bound < lower_bound:
            lower_bound, upper_bound = upper_bound, lower_bound
        half_width = _safe_float(half_width, (upper_bound - lower_bound) / 2.0)

        explanation_lines = []
        shap_vals, base_value, shap_err = self._get_shap_or_contrib(X, raw_pred)

        if shap_vals is not None:
            feature_names = X.columns
            if self.target_transform == "log1p":
                base_price_approx = self._to_price_scale(base_value)
                explanation_lines.append(
                    f"📌 模型基準單價約為 {base_price_approx:.1f} 萬 / 坪（對數基準：{base_value:.2f}），以下條件使價格進行調整："
                )
            else:
                explanation_lines.append(
                    f"📌 模型基準單價約為 {base_value:.1f} 萬 / 坪，以下條件使價格進行調整："
                )

            idx_sorted = np.argsort(np.abs(shap_vals))[::-1]
            shown_count = 0
            for i in idx_sorted:
                feat = feature_names[i]
                val = X.iloc[0][feat]
                shap_val = _safe_float(shap_vals[i], 0.0)
                if val == 0 and feat.startswith(
                    ("district_", "building_type_", "main_use_")
                ):
                    continue
                human_text = self._feature_to_human(feat, val)
                direction = "推升" if shap_val > 0 else "下修"
                if self.target_transform == "log1p":
                    # 以局部斜率將對數貢獻度近似換算為「萬/坪」影響量
                    approx_ping_impact = abs(
                        self._to_price_scale(base_value + shap_val) - self._to_price_scale(base_value)
                    )
                    explanation_lines.append(
                        f"👉 {human_text}，使單價約 {direction} {approx_ping_impact:.1f} 萬 / 坪"
                    )
                else:
                    explanation_lines.append(
                        f"👉 {human_text}，使單價約 {direction} {abs(shap_val):.1f} 萬 / 坪"
                    )
                shown_count += 1
                if shown_count >= 10:
                    break
        else:
            explanation_lines.append(
                "📌 目前環境無法產生 SHAP 細項拆解，直接顯示模型預測結果："
            )
            if shap_err:
                explanation_lines.append(f"（除錯原因：{shap_err}）")

        explanation_lines.append(
            f"\n➡️ 綜合以上因素後，模型推估本案合理單價約為 {pred:.1f} 萬 / 坪（MC 平均：{mc_mean:.1f}，SD：{mc_std:.1f}）。"
        )
        explanation_lines.append(
            f"📊 90% 預測區間：約 {lower_bound:.1f} ～ {upper_bound:.1f} 萬 / 坪（±{half_width:.1f} 萬 / 坪，來源：{self.interval_source}）。"
        )

        return {
            "predicted_price": pred,
            "mc_mean": mc_mean,
            "mc_std": mc_std,
            "ci_90_lower": lower_bound,
            "ci_90_upper": upper_bound,
            "ci_90_radius": half_width,
            "confidence_pct": 90,
            "interval_source": self.interval_source,
            "explanation": "\n".join(explanation_lines),
        }