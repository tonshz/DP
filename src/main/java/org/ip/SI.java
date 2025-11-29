package org.ip;

import org.ojalgo.optimisation.Expression;
import org.ojalgo.optimisation.ExpressionsBasedModel;
import org.ojalgo.optimisation.Optimisation;
import org.ojalgo.optimisation.Variable;

import java.sql.*;
import java.util.*;
import java.util.stream.Collectors;

public class SI {

    // Database connection parameters
    private static final String URL = "jdbc:sqlserver://localhost:1433;databaseName=tpch";
    private static final String USER = "sa";
    private static final String PASS = "******";

    private double epsilon;
    private double beta;
    private int l;
    private int tau;
    private final Random random;
    private Map<Set<String>, Double> V;
    private double fV;

    public SI(long seed) {
        random = new Random(seed);
    }

    public void setParameters(double epsilon, double beta, int l, int D) {
        this.epsilon = epsilon;
        this.beta = beta;
        this.l = l;
        this.tau = (int) Math.ceil((2.0 / epsilon) * Math.log((D + 1) / beta));
        System.out.println("τ=" + tau + ", ε=" + epsilon + ", β=" + beta + ", l=" + l);
    }

    public static void main(String[] args) throws Exception {
        SI si = new SI(20251029L);
        si.setParameters(0.5, 1e-4, 1, 1_000_000);
        double result = si.runShiftedInverse();
        double nonPrivate = si.fV;

        double cost = Math.abs(result - nonPrivate);
        System.out.println("Non-private result = " + String.format("%.2f", nonPrivate));
        System.out.println("DP Result = " + String.format("%.2f", result));
        System.out.println("Privacy cost = " + String.format("%.2f", cost));
        System.out.println("Deviation = " + String.format("%.2f%%", cost / nonPrivate * 100));
    }

    public double runShiftedInverse() throws SQLException {
        Map<String, Double> userContributions = getQueryResults();
        List<String> allUsers = new ArrayList<>(userContributions.keySet());
        V = generateLUserCombinations(allUsers, userContributions, l);
        if (V.isEmpty()) return 0.0;

        fV = V.values().stream().mapToDouble(Double::doubleValue).sum();

        List<Double> psiValues;
        if (l == 1) {
            psiValues = computePsiValues(userContributions);
        } else {
            psiValues = new ArrayList<>();
            for (int j = 0; j <= 2 * tau; j++) {
                psiValues.add(computePsiLP(V, j));
            }
        }

        Map<Double, Double> scores = computeScoresShiftedInverse(psiValues);

        return exponentialMechanismSample(scores);
    }

    private Map<String, Double> getQueryResults() throws SQLException {
        Map<String, Double> map = new HashMap<>();
        String sql = "SELECT SUM(ps_supplycost * ps_availqty) " +
                "FROM partsupp " +
                "JOIN supplier ON ps_suppkey = s_suppkey " +
                "JOIN nation ON s_nationkey = n_nationkey " +
                "WHERE n_name = 'JAPAN'";

        String processSql = rewriteSql(sql);
        try (Connection conn = DriverManager.getConnection(URL, USER, PASS);
             PreparedStatement stmt = conn.prepareStatement(processSql);
             ResultSet rs = stmt.executeQuery()) {
            while (rs.next()) {
                String suppKey = rs.getString("ps_suppkey");
                String partKey = rs.getString("ps_partkey");
                String tupleId = suppKey + "_" + partKey;
                double amount = rs.getDouble("supply_value");

                if (!map.containsKey(tupleId)) {
                    map.put(tupleId, amount);
                }
            }
        }
        System.out.println("Read Data Size: " + map.size());
        return map;
    }

    private String rewriteSql(String sql) {
        StringBuilder sqlBuilder = new StringBuilder();
        sqlBuilder.append(sql);
        int start = sqlBuilder.indexOf("SELECT");
        int end = sqlBuilder.indexOf("FROM");
        sqlBuilder.replace(start, end, "SELECT ps_suppkey, ps_partkey, (ps_supplycost * ps_availqty) AS supply_value ");
        System.out.println("RewriteSql: " + sqlBuilder);
        return sqlBuilder.toString();
    }

    private Map<Set<String>, Double> generateLUserCombinations(List<String> users, Map<String, Double> contributions, int l) {
        Map<Set<String>, Double> map = new HashMap<>();
        if (l > users.size()) return map;

        List<Set<String>> allComb = generateAllCombinations(users, l);
        for (Set<String> c : allComb) {
            double sum = c.stream().mapToDouble(contributions::get).sum();
            map.put(c, sum);
        }
        return map;
    }

    private List<Set<String>> generateAllCombinations(List<String> users, int l) {
        List<Set<String>> result = new ArrayList<>();
        backtrack(users, l, 0, new LinkedHashSet<>(), result);
        return result;
    }

    private void backtrack(List<String> users, int l, int start, Set<String> temp, List<Set<String>> res) {
        if (temp.size() == l) {
            res.add(new HashSet<>(temp));
            return;
        }
        for (int i = start; i < users.size(); i++) {
            temp.add(users.get(i));
            backtrack(users, l, i + 1, temp, res);
            temp.remove(users.get(i));
        }
    }

    private List<Double> computePsiValues(Map<String, Double> userTotals) {
        List<Map.Entry<String, Double>> sortedUsers = new ArrayList<>(userTotals.entrySet());
        sortedUsers.sort((a, b) -> Double.compare(b.getValue(), a.getValue()));

        int m = Math.min(2 * tau, sortedUsers.size());
        double[] topPrefix = new double[m + 1];
        for (int k = 1; k <= m; k++) {
            topPrefix[k] = topPrefix[k - 1] + sortedUsers.get(k - 1).getValue();
        }

        List<Double> psi = new ArrayList<>(2 * tau + 1);
        for (int j = 0; j <= 2 * tau; j++) {
            int cut = Math.min(j, m);
            double val = fV - topPrefix[cut];
            psi.add(val);
        }
        return psi;
    }

    public static double computePsiLP(Map<Set<String>, Double> V, int j) {
        Set<String> allUsers = new HashSet<>();
        for (Set<String> x : V.keySet()) {
            allUsers.addAll(x);
        }
        List<String> userList = new ArrayList<>(allUsers);

        ExpressionsBasedModel model = new ExpressionsBasedModel();

        Map<String, Variable> wUsers = new HashMap<>();
        for (String u : userList) {
            Variable var = Variable.make("w_" + u).lower(0.0).upper(1.0);
            model.addVariable(var);
            wUsers.put(u, var);
        }

        List<Variable> wCombs = new ArrayList<>();
        int combIdx = 0;
        for (Set<String> comb : V.keySet()) {
            String name = "w_x_" + comb.stream().sorted().collect(Collectors.joining("_"));
            Variable var = Variable.make(name).lower(0.0).upper(1.0);
            model.addVariable(var);
            wCombs.add(var);
            combIdx++;
        }

        combIdx = 0;
        for (Set<String> comb : V.keySet()) {
            Expression expr = model.addExpression("combConstr_" + combIdx);
            expr.set(wCombs.get(combIdx), 1.0);
            for (String u : comb) {
                expr.set(wUsers.get(u), -1.0);
            }
            expr.upper(0.0);
            combIdx++;
        }

        Expression sumUsers = model.addExpression("sumUsers");
        for (Variable var : wUsers.values()) {
            sumUsers.set(var, 1.0);
        }
        sumUsers.upper(j);

        Expression objective = model.addExpression("objective");
        combIdx = 0;
        for (Set<String> comb : V.keySet()) {
            double psi = V.get(comb);
            objective.set(wCombs.get(combIdx), psi);
            combIdx++;
        }
        objective.weight(1.0);

        Optimisation.Result result = model.maximise();
        double sumPsi = V.values().stream().mapToDouble(Double::doubleValue).sum();
        return sumPsi - result.getValue();
    }

    private Map<Double, Double> computeScoresShiftedInverse(List<Double> psi) {
        TreeSet<Double> candidates = new TreeSet<>();
        candidates.addAll(psi);
        for (int i = 0; i + 1 < psi.size(); i++) {
            double a = psi.get(i), b = psi.get(i + 1);
            candidates.add(0.5 * (a + b));
        }

        Map<Double, Double> scores = new HashMap<>();
        for (double r : candidates) {
            int j = locateInterval(r, psi);
            double score;
            if (j == -1) {
                score = -tau - 1;
            } else {
                score = -Math.abs(j - tau);
            }
            scores.put(r, score);
        }
        return scores;
    }

    private int locateInterval(double r, List<Double> psi) {
        final int m = psi.size();
        for (int j = 0; j < m; j++) {
            if (approxEqual(r, psi.get(j))) return j;
        }
        for (int j = 1; j < m; j++) {
            if (r <= psi.get(j - 1) + 1e-12 && r > psi.get(j) - 1e-12) {
                return j;
            }
        }
        return -1;
    }

    private boolean approxEqual(double a, double b) {
        double tol = 1e-9 * Math.max(1.0, Math.max(Math.abs(a), Math.abs(b)));
        return Math.abs(a - b) <= tol;
    }

    private double exponentialMechanismSample(Map<Double, Double> scores) {
        List<Map.Entry<Double, Double>> entries = new ArrayList<>(scores.entrySet());

        double sumExp = 0;
        List<Double> probs = new ArrayList<>(entries.size());
        for (Map.Entry<Double, Double> e : entries) {
            double p = Math.exp(epsilon * e.getValue() / 2.0);
            sumExp += p;
            probs.add(p);
        }

        double r = random.nextDouble() * sumExp;
        double cum = 0;
        for (int i = 0; i < entries.size(); i++) {
            cum += probs.get(i);
            if (cum >= r) return entries.get(i).getKey();
        }
        return entries.get(entries.size() - 1).getKey();
    }
}
