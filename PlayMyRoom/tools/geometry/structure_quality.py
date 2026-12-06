"""Conservative comparison gates. Passing is necessary, not sufficient for user acceptance."""


def assess(before,after):
    reasons=[]
    if after['iou']<before['iou']+.05:reasons.append('silhouette_area_did_not_improve_by_0.05')
    if after['boundary_p95_px'] is None or after['boundary_p95_px']>before['boundary_p95_px']:
        reasons.append('worst_boundary_errors_increased_or_no_surface')
    if after['raw_depth_coverage']<before['raw_depth_coverage']*.9:reasons.append('observed_depth_coverage_lost')
    if after['raw_depth_median_error_m'] is None or after['raw_depth_median_error_m']>before['raw_depth_median_error_m']+.005:
        reasons.append('raw_depth_agreement_worsened_over_5mm')
    return dict(numerical_gates_passed=not reasons,status='rejected' if reasons else 'needs_visual_review',
                reasons=reasons,physical_accuracy_verified=False,user_shape_quality_accepted=False)
