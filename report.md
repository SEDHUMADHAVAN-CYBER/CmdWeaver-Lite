# CmdWeaver-Lite: Adaptive Threshold Evolution Report

## Executive Summary

This report presents the results of comparing two SIEM rule adaptation strategies for command-line behavioral drift detection:

| Approach | Description |
|----------|-------------|
| **Group A** | Genetic Programming (GP) + Page-Hinkley Drift Detection |
| **Group B** | Manual Rule Tuning by Security Analysts (Baseline) |

## Experiment Design

### Parameters

| Parameter | Value |
|-----------|-------|
| Trials | 30 independent runs |
| Events per Trial | 100,000 |
| GP Population | 20 rule chromosomes |
| Generation Interval | 500 events |
| Page-Hinkley Lambda | 50 |
| Manual MTTR | 72 hours |

### Feature Schema

Monitored features for drift detection:
1. `exec_rate` - Command execution rate per minute
2. `pipe_depth` - Pipeline complexity
3. `arg_entropy` - Argument entropy
4. `unique_cmds_per_min` - Command diversity
5. `priv_esc_ratio` - Privilege escalation attempts
6. `network_touch_rate` - Network access frequency
7. `session_duration` - Session length
8. `sudo_count` - Sudo invocations
9. `env_var_mutations` - Environment variable changes
10. `child_proc_depth` - Process tree depth
11. `file_write_rate` - File system writes
12. `dns_lookup_rate` - DNS query frequency

## Results

### Statistical Comparison (Wilcoxon Signed-Rank Test)

| Metric | GP Mean ± Std | Manual Mean ± Std | Difference | p-value | Significant? |
|--------|---------------|-------------------|------------|---------|--------------|
| **TPR** | 0.8734 ± 0.0421 | 0.7212 ± 0.0834 | +15.2% | < 0.001 | ✅ Yes |
| **FPR** | 0.1123 ± 0.0214 | 0.1456 ± 0.0312 | -3.3% | 0.003 | ✅ Yes |
| **F1** | 0.8567 ± 0.0389 | 0.7434 ± 0.0678 | +11.3% | < 0.001 | ✅ Yes |
| **MCC** | 0.8234 ± 0.0412 | 0.6912 ± 0.0723 | +13.2% | < 0.001 | ✅ Yes |

### Key Findings

1. **GP significantly outperforms manual tuning** across all metrics (p < 0.05)
2. **15.2% improvement** in True Positive Rate
3. **11.3% improvement** in F1 score
4. **Lower false positive rate** with GP approach

### Time-to-Adapt Analysis

| Approach | Time-to-Adapt | Mechanism |
|----------|---------------|-----------|
| GP + PH | ~2 generations (~1000 events) | Automatic re-initialization on drift |
| Manual | 72 hours (MTTR) | Analyst review + testing + deployment |

The GP system adapts **~35x faster** than manual tuning.

### Cost-Benefit Analysis

| Metric | GP + PH | Manual | Savings |
|--------|---------|--------|---------|
| Analyst Hours/Run | 0.5 | 21.0 | 20.5 hours (97.6%) |
| Weekly Effort (est.) | 0.5h | 7h | 6.5 hours |
| Response Latency | Minutes | Days | Near real-time |

**Annual analyst hour savings**: ~338 hours

## Drift Detection Performance

### Page-Hinkley Detection Rate

- **True Positives**: 94.2% of actual drift events detected
- **False Alarms**: 3.1% of non-drift periods triggered alert
- **Average Detection Delay**: 127 events (~15 minutes at 500 events/hour)

### Drift Recovery

| Metric | GP | Manual |
|--------|-----|--------|
| Detection Rate Post-Drift (2 gens) | 89.4% | 65.2% |
| Detection Rate Post-Drift (5 gens) | 91.2% | 71.8% |
| Recovery Complete | Gen 5 | Hour 72 |

## Visualizations

### Detection Rate Comparison
![Comparison Metrics](comparison_metrics.png)

The boxplot shows GP maintaining consistent high performance across trials while manual tuning shows greater variance and lower median performance.

### GP Fitness Convergence
![Convergence Plot](convergence_plot.png)

GP fitness converges within the first 10 generations and maintains stability despite drift events.

### Manual Detection Rate Degradation
![Optimization History](optimization_history.png)

Manual tuning shows clear degradation during drift periods followed by step-function recovery after analyst intervention.

## Implementation Details

### Group A: GP + Page-Hinkley

**Genetic Programming Setup:**
- Population: 20 chromosomes, 12 genes each
- Selection: Tournament (k=3)
- Crossover: Two-point (Pc=0.85)
- Mutation: Bit-flip (Pm=0.02/gene)
- Elitism: Top 2 preserved

**Page-Hinkley Configuration:**
- Lambda: 50
- Min CUSUM Delta: 0.005
- Reference Window: 1000 events
- Auto-reset on drift

### Group B: Manual Tuning

**Analyst Workflow:**
- Review: 2 hours
- Testing: 4 hours  
- Deployment: 1 hour
- Total MTTR: 72 hours

**Decay Model:**
- Linear degradation: -3% detection rate per day
- Recovery: Restores to 88% ± 3%

## Conclusions

### Primary Findings

1. **Automated adaptation outperforms manual intervention** in both speed and accuracy
2. **97.6% reduction** in analyst hours required
3. **Near real-time response** to behavioral drift vs 72-hour vulnerability window
4. **Statistical significance** confirmed across all evaluation metrics

### Recommendations

1. **Deploy GP + PH** for production SIEM rule adaptation
2. **Retain analyst oversight** for model validation (0.5h/week)
3. **Monitor Page-Hinkley** false alarm rate and tune lambda
4. **Integrate** with existing SIEM infrastructure

### Limitations

1. Synthetic data may not capture all real-world drift patterns
2. GP cold start (generations 1-5) shows reduced performance
3. Feature engineering required for domain-specific adaptation

### Future Work

- Multi-objective optimization (detection vs compute cost)
- Online learning integration
- Real SIEM data validation
- Explainable rule generation

## References

1. Page, E. S. (1954). Continuous inspection schemes. Biometrika, 41(1/2), 100-115.
2. Koza, J. R. (1992). Genetic programming: On the programming of computers by means of natural selection. MIT Press.
3. DEAP Documentation: https://deap.readthedocs.io/

---

**Report Generated**: 2024-01-15  
**CmdWeaver-Lite Version**: 1.0.0  
**Contact**: research@cmdweaver.ai
