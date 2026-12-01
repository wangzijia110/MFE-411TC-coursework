# MFE411TC Case 4 presentation rehearsal

The cues target 4 minutes 33 seconds. Rehearse aloud and adjust the delivery to leave time for slide changes.

## 1. Opening (0:00–0:23)

Suppose a condenser cooling-water disturbance triggers a process alarm. The alarm clears, but the disturbance persists. Would the shift engineer still have enough evidence to investigate? I use the Tennessee Eastman simulation to test whether a monitor can sustain that signal and quantify what happens to its response time.

## 2. Problem (0:23–0:52)

Fault five is a step in condenser cooling-water inlet temperature. The simulated plant has feedback loops, so measured trends can settle while the disturbance continues. I separate the engineering decisions: how soon a signal can open a check, and whether it remains visible long enough to support continued investigation. I measure both when comparing the methods.

## 3. Data and independence (0:52–1:28)

Each run contains forty-one measurements and eleven manipulated variables. I grouped records by complete simulation run. Three hundred normal training runs fit the models and two hundred calibrate the thresholds. Separate normal and fault files provide testing. Matching the run prefixes showed that all five fault groups share their first eight hours with the normal test trajectories. Counting those prefixes again would repeatedly count the same evidence, so normal false alarms use the normal file once.

## 4. Model and controls (1:28–2:07)

Static principal component analysis uses the current observation. Dynamic PCA stacks it with nine earlier observations. EWMA, an exponentially weighted moving average, smooths the scores using current and past values. Crossing the two changes shows how much each contributes. Hotelling’s T squared measures unusual variation in the retained subspace. Q measures the residual. I scale the two scores and calibrate their maximum to give each detector the same calibration target.

## 5. Main result (2:07–2:50)

The bars count the fraction of fault-labelled samples that still alarm after the first hour. Static PCA flags about a quarter. Smoothing alone reaches sixty-one percent, and adding lagged inputs alone reaches sixty-nine percent. Together the changes reach nearly complete late coverage. Resampling whole, paired runs gives an interval from about seventy-four point nine to seventy-five point three percentage points for the gain over static PCA. That interval describes variability across simulations with the same fitted models.

## 6. Latency and alarm burden (2:50–3:28)

A persistent signal has a cost. For fault five the median first alert moves from the first fault-labelled sample to six minutes later, and first-hour coverage falls. Fault one also shows a delay. On normal test runs the combined method produces fewer separate alarm episodes, even though both sample-level false-alarm rates are near one percent. These metrics distinguish interruptions to the shift team from the fraction of samples flagged.

## 7. Diagnostic use (3:28–4:02)

At the combined detector’s first alert, separator temperature and separator cooling-water outlet temperature have the two largest average contribution shares. Those signals help prioritise a trend check. They are downstream responses, so the shift engineer should inspect relevant water and valve trends before escalating. The benchmark provides the injected fault label, while the contribution analysis describes the monitor’s response.

## 8. Recommendation (4:02–4:33)

I would test two advisory roles in shadow mode. Static PCA can open a check, and the dynamic smoothed monitor can help decide whether to continue it. Process engineering and shift supervision should review repeated episodes and early misses across operating modes before changing what operators see. The best evidence here is for sustained detection of one simulated condenser disturbance. The next test is whether that benefit transfers to real operating periods.

## Recording checks

- Review the slide notes and adapt the spoken explanation in your own words.
- Record your own presentation and verify playback, with a duration of 5 minutes or less and a file size of 50 MB or less.
- Use the course AI declaration to document the assistance and your own verification.