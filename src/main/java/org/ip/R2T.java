package org.ip;

import org.ojalgo.optimisation.Expression;
import org.ojalgo.optimisation.ExpressionsBasedModel;
import org.ojalgo.optimisation.Optimisation;
import org.ojalgo.optimisation.Variable;

import java.sql.*;
import java.util.*;
import java.util.stream.Collectors;

public class R2T {

    private final Map<String, Double> queryResultMap = new HashMap<>();
    private final Random rng;
    private double epsilon;
    private double beta;
    private int GSQ;

    public R2T(long seed) {
        this.rng = new Random(seed);
    }

    public static void main(String[] args) throws Exception {
        // Database connection parameters
        String jdbcUrl = "jdbc:sqlserver://localhost:1433;databaseName=tpch";
        String user = "sa";
        String password = "******";

        R2T r2t = new R2T(20251029L);
        r2t.setParameters(1, 1e-4, 999_999);
        r2t.getQueryResults(jdbcUrl, user, password);

        double dpResult = r2t.runR2TWithEarlyStop();

        double nonPrivate = r2t.queryResultMap.values().stream().mapToDouble(Double::doubleValue).sum();
        double cost = Math.abs(dpResult - nonPrivate);

        System.out.println("Non-private result = " + String.format("%.2f", nonPrivate));
        System.out.println("Privacy cost       = " + String.format("%.2f", cost));
        System.out.println("Deviation           = " + String.format("%.2f%%", cost / Math.max(1e-12, nonPrivate) * 100));
    }

    public void setParameters(double epsilon, double beta, int GSQ) {
        this.epsilon = epsilon;
        this.beta = beta;
        this.GSQ = GSQ;
    }

    public void getQueryResults(String jdbcUrl, String user, String password) throws SQLException {
        String sql = "SELECT SUM(l.L_EXTENDEDPRICE * (1 - l.L_DISCOUNT)) " +
                "FROM lineitem l " +
                "JOIN supplier s ON l.l_suppkey = s.s_suppkey " +
                "JOIN orders o   ON l.l_orderkey = o.o_orderkey " +
                "JOIN customer c ON o.o_custkey = c.c_custkey " +
                "WHERE o.o_orderdate >= '1996-12-01' ";

        String processSql = rewriteSql(sql);

        try (Connection conn = DriverManager.getConnection(jdbcUrl, user, password);
             PreparedStatement ps = conn.prepareStatement(processSql)) {
            try (ResultSet rs = ps.executeQuery()) {
                queryResultMap.clear();
                while (rs.next()) {
                    String s_suppkey = rs.getString("s_suppkey");
                    String c_custkey = rs.getString("c_custkey");
                    String o_orderkey = rs.getString("o_orderkey");
                    String tupleId = s_suppkey + "_" + c_custkey + "_" + o_orderkey;

                    double contribution = rs.getDouble("ContributionValue");
                    queryResultMap.put(tupleId, Math.max(0, contribution));
                }
            }
        }
    }

    private String rewriteSql(String sql) {
        StringBuilder sqlBuilder = new StringBuilder();
        sqlBuilder.append(sql);
        int start = sqlBuilder.indexOf("SELECT");
        int end = sqlBuilder.indexOf("FROM");
        sqlBuilder.replace(start, end, "SELECT s_suppkey, c_custkey, o_orderkey, " +
                "l.L_EXTENDEDPRICE * (1 - l.L_DISCOUNT) AS ContributionValue ");
        System.out.println("RewriteSql: " + sqlBuilder);
        return sqlBuilder.toString();
    }

    private double computeTjOnce(int tau) {
        if (tau <= 0) return Double.NEGATIVE_INFINITY;

        double lnGSQ = Math.log(GSQ); // natural log
        double scale = (lnGSQ * tau) / epsilon;
        double calibration = lnGSQ * Math.log(lnGSQ / beta) * tau / epsilon;
        double noise = laplace(scale);
        return noise - calibration;
    }

    private double laplace(double b) {
        if (b <= 0) return 0.0;
        double u = rng.nextDouble() - 0.5;
        return -b * Math.signum(u) * Math.log(1 - 2 * Math.abs(u));
    }

    private double topTauSum(int tau, List<Double> sortedDescValues) {
        int take = Math.min(tau, sortedDescValues.size());
        double sum = 0.0;
        for (int i = 0; i < take; i++) sum += sortedDescValues.get(i);
        return sum;
    }

    public static double solveLP(int tau, List<Double> values) {
        int n = values.size();
        if (tau <= 0 || n == 0) return 0.0;

        ExpressionsBasedModel model = new ExpressionsBasedModel();

        Variable[] x = new Variable[n];
        for (int i = 0; i < n; i++) {
            x[i] = Variable.make("x" + i)
                    .lower(0.0)
                    .upper(1.0)
                    .weight(values.get(i));
            model.addVariable(x[i]);
        }

        Expression cardinality = model.addExpression("Cardinality");
        for (Variable var : x) cardinality.set(var, 1.0);
        cardinality.upper(tau);

        Optimisation.Result result = model.maximise();
        double val = result.getValue();
        return Double.isNaN(val) ? 0.0 : val;
    }

    private List<Integer> generateTauSequenceLimited() {
        List<Integer> sequence = new ArrayList<>();
        int startTau = Math.min(GSQ, queryResultMap.size());
        if (startTau <= 0) return sequence;

        int maxPow = (int) Math.floor(Math.log(startTau) / Math.log(2));
        for (int i = 0; i <= maxPow; i++) {
            int tau = (int) (startTau / Math.pow(2, i));
            if (tau >= 1) sequence.add(tau);
        }

        sequence = sequence.stream().distinct().sorted(Comparator.reverseOrder()).collect(Collectors.toList());
        if (sequence.size() > 32) sequence = sequence.subList(0, 32);
        return sequence;
    }

    public double runR2TWithEarlyStop() {
        if (queryResultMap.isEmpty()) return 0.0;

        List<Double> valuesDesc = queryResultMap.values().stream()
                .sorted(Comparator.reverseOrder())
                .collect(Collectors.toList());

        List<Integer> tauSequence = generateTauSequenceLimited();
        System.out.println("Start R2T algorithm (Early-Stop version), data size: " + valuesDesc.size() + " tuples");

        double Q_tilde = Double.NEGATIVE_INFINITY;
        int bestTau = 0;

        for (int tau : tauSequence) {
            double Q_hat;
            if (tau <= 5000) {
                List<Double> subValues = valuesDesc.subList(0, Math.min(tau, valuesDesc.size()));
                Q_hat = solveLP(tau, subValues);
            } else {
                Q_hat = topTauSum(tau, valuesDesc);
                System.out.println("τ=" + tau + " too large for LP -> using greedy sum");
            }

            double Tj = computeTjOnce(tau);
            double current = Q_hat + Tj;

            if (current > Q_tilde) {
                Q_tilde = current;
                bestTau = tau;
            }

            if (current <= Q_tilde) {
                System.out.println("Early-Stop at τ=" + tau + " (current ≤ best), break.");
                break;
            }
        }

        System.out.println("Optimal τ=" + bestTau + ", DP result=" + String.format("%.2f", Q_tilde));
        return Q_tilde;
    }
}
