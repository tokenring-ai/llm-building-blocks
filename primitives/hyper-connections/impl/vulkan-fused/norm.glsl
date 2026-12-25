// The sum of one number over a workgroup of GROUP invocations, whatever the size of its subgroups.
shared float squares_of[GROUP / LEAST_SUBGROUP];
float group_sum(float v) {
    v = subgroupAdd(v);
    if (subgroupElect()) squares_of[gl_SubgroupID] = v;
    barrier();
    v = 0.0;
    EACH(i, GROUP / LEAST_SUBGROUP) if (i < gl_NumSubgroups) v += squares_of[i];
    return v;
}
