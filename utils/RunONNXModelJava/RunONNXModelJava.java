// SPDX-License-Identifier: Apache-2.0

//===-------------------- RunONNXModelJava.java --------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Run a model compiled to a jar (onnx-mlir --EmitJNI) with random inputs, the
// way utils/RunONNXModel.py runs a compiled .so: the same option names, input
// generation rules (--shape-info, --lower-bound, --upper-bound, --seed) and
// output lines. It uses only the Java runtime of the model (com.ibm.onnxmlir),
// no numpy and no Python, so it runs wherever the model's jar runs.
//
//   java -jar RunONNXModelJava.jar --load-model model.jar [options]
//   java -cp model.jar:RunONNXModelJava.jar RunONNXModelJava [options]
//   java -cp model.jar RunONNXModelJava.java [options]    (from source)
//
// See README.md for the options.
//
//===----------------------------------------------------------------------===//

import com.ibm.onnxmlir.OMModel;
import com.ibm.onnxmlir.OMTensor;
import com.ibm.onnxmlir.OMTensorList;

import java.io.File;
import java.lang.management.ManagementFactory;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.math.BigDecimal;
import java.math.MathContext;
import java.net.URL;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.DoubleSummaryStatistics;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.LongConsumer;
import java.util.function.LongFunction;

public class RunONNXModelJava {

  // ===========================================================================
  // Options.

  static String loadModel = null; // --load-model: a directory or a .jar
  static String modelName = "model"; // -o, --default-model-name
  static boolean printSignatures = false, printCompilationInfo = false;
  static boolean printInput = false, printOutput = false;
  static String shapeInfo = "", lowerBound = "", upperBound = "";
  static long seed = 42;
  static int warmup = 0, iterations = 1;
  static int pool = 0; // --pool: 0 = no pool, sequential

  // Options of RunONNXModel.py that this tool does not have.
  static final List<String> UNSUPPORTED = Arrays.asList("-m", "--model", "-c",
      "--compile-args", "-C", "--compile-only", "--save-model", "--cache-model",
      "--write-compile-log", "--verify", "--verify-all-ops",
      "--verify-with-softmax", "--verify-with-cosine-similarity",
      "--cosine-threshold", "--verify-every-value", "--rtol", "--atol",
      "--save-onnx", "--save-ref", "--load-ref", "--use-npy",
      "--load-ref-from-numpy", "--inputs-from-arrays", "--input-value",
      "--config-file", "--report", "--write-runtime-log", "-onnxmlir-args");

  static final String USAGE = String.join("\n",
      "usage: RunONNXModelJava [options]",
      "  --load-model PATH         compiled model: a .jar, or a directory with",
      "                            <name>.jar (name from -o). Without it, the",
      "                            model jar must be on the class path",
      "  -o, --default-model-name NAME   jar name in --load-model's directory",
      "                            (default: model)",
      "  --print-signatures        print the input and output signatures",
      "  --print-compilation-info  print the compilation info in the model",
      "  --print-input             print the inputs",
      "  --print-output            print the outputs",
      "  --shape-info STR          values of dynamic dims, e.g. 0:1x10x20,1:7x5x3",
      "                            (ID: input, N-M: range, -1: all inputs; a dim",
      "                            of -1 keeps the signature's value)",
      "  --lower-bound STR         per-type lower bound of random inputs,",
      "                            e.g. int64:-10,float32:-0.2",
      "  --upper-bound STR         per-type upper bound, e.g. int64:10,float32:0.2",
      "  --seed N                  seed of the random inputs (default 42;",
      "                            negative: a different seed each run)",
      "  -w, --warmup N            warmup runs (default 0)",
      "  -n, --n-iteration N       timed runs (default 1)",
      "  --pool N                  run parallel regions on N threads lent by",
      "                            this JVM (models compiled with --parallel,",
      "                            onnx-mlir built with pomp); default: no pool",
      "  -h, --help                print this help",
      "Not available (no compiler, no numpy): " + String.join(" ", UNSUPPORTED));

  // Prints the error and exits. Callers write "throw fail(...)", so that the
  // compiler knows they stop there; the exception is never thrown.
  static RuntimeException fail(String msg) {
    System.err.println("error: " + msg);
    System.exit(1);
    return new IllegalStateException(msg);
  }

  static void parseArgs(String[] args) {
    for (int i = 0; i < args.length; i++) {
      String a = args[i], val = null;
      int eq = a.indexOf('=');
      if (a.startsWith("-") && eq > 0) {
        val = a.substring(eq + 1);
        a = a.substring(0, eq);
      }
      if (UNSUPPORTED.contains(a))
        throw fail("option " + a + " is not available in RunONNXModelJava (no "
            + "compiler, no numpy); see --help");
      switch (a) {
      case "-h":
      case "--help":
        System.out.println(USAGE);
        System.exit(0);
        return;
      case "--print-signatures":
        printSignatures = true;
        continue;
      case "--print-compilation-info":
        printCompilationInfo = true;
        continue;
      case "--print-input":
        printInput = true;
        continue;
      case "--print-output":
        printOutput = true;
        continue;
      default:
        break;
      }
      if (val == null) {
        if (i + 1 >= args.length)
          throw fail("option " + a + " needs a value; see --help");
        val = args[++i];
      }
      switch (a) {
      case "--load-model":
        loadModel = val;
        break;
      case "-o":
      case "--default-model-name":
        modelName = val;
        break;
      case "--shape-info":
        shapeInfo = val;
        break;
      case "--lower-bound":
        lowerBound = val;
        break;
      case "--upper-bound":
        upperBound = val;
        break;
      case "--seed":
        seed = (long) Double.parseDouble(val); // as int(float(args.seed))
        break;
      case "-w":
      case "--warmup":
        warmup = nonNegative(a, val);
        break;
      case "-n":
      case "--n-iteration":
        iterations = nonNegative(a, val);
        if (iterations == 0)
          throw fail(a + " must be positive");
        break;
      case "--pool":
        pool = nonNegative(a, val);
        break;
      default:
        throw fail("unknown option " + a + "; see --help");
      }
    }
  }

  static int nonNegative(String opt, String val) {
    try {
      int v = Integer.parseInt(val);
      if (v >= 0)
        return v;
    } catch (NumberFormatException e) {
    }
    throw fail(opt + " expects a non-negative integer, got '" + val + "'");
  }

  // ===========================================================================
  // Loading the model: with --load-model, run again in a JVM whose class path
  // has the model jar (a JVM cannot add it to its own), and OM_CONSTANT_PATH
  // set to its directory, as RunONNXModel.py does.

  static final String RELAUNCHED = "RUN_ONNX_MODEL_JAVA_RELAUNCHED";

  static void relaunchWithModel(String[] args) throws Exception {
    File jar = new File(loadModel);
    if (jar.isDirectory())
      jar = new File(jar, modelName + ".jar");
    if (!jar.isFile())
      throw fail("Input model " + jar.getPath() + " does not exist");
    URL self = RunONNXModelJava.class.getProtectionDomain().getCodeSource()
                   .getLocation();
    File me = new File(self.toURI());
    List<String> cmd = new ArrayList<>();
    cmd.add(System.getProperty("java.home") + File.separator + "bin"
            + File.separator + "java");
    cmd.addAll(ManagementFactory.getRuntimeMXBean().getInputArguments());
    cmd.add("-cp");
    if (me.getName().endsWith(".java")) { // run from source
      cmd.add(jar.getPath());
      cmd.add(me.getPath());
    } else {
      cmd.add(jar.getPath() + File.pathSeparator + me.getPath());
      cmd.add(RunONNXModelJava.class.getName());
    }
    cmd.addAll(Arrays.asList(args));
    ProcessBuilder pb = new ProcessBuilder(cmd).inheritIO();
    Map<String, String> env = pb.environment();
    env.put(RELAUNCHED, "1");
    if (!env.containsKey("OM_CONSTANT_PATH")) {
      File dir = jar.getAbsoluteFile().getParentFile();
      env.put("OM_CONSTANT_PATH", dir.getPath());
    }
    System.exit(pb.start().waitFor());
  }

  // ===========================================================================
  // The pool: OMPool exists only in the javaruntime.jar of onnx-mlir builds
  // with pomp (ONNX_MLIR_USE_POMP), so look it up at run time. This tool then
  // compiles and runs with any build.

  static final class Pool {
    private static Class<?> cls;
    static int ok, errOpen; // OMPool.OK, OMPool.ERR_OPEN

    static boolean available() {
      try {
        cls = Class.forName("com.ibm.onnxmlir.OMPool");
        ok = cls.getField("OK").getInt(null);
        errOpen = cls.getField("ERR_OPEN").getInt(null);
      } catch (ClassNotFoundException e) {
        return false;
      } catch (ReflectiveOperationException e) {
        throw new RuntimeException("OMPool does not match this tool", e);
      }
      return (Boolean) call("isSupported");
    }

    static Object call(String name, Object... args) {
      try {
        Class<?>[] types = new Class<?>[args.length];
        for (int i = 0; i < args.length; i++)
          types[i] = int.class; // every OMPool call used here takes ints
        Method m = cls.getMethod(name, types);
        return m.invoke(null, args);
      } catch (InvocationTargetException e) {
        throw new RuntimeException("OMPool." + name + " failed",
            e.getCause());
      } catch (ReflectiveOperationException e) {
        throw new RuntimeException("OMPool." + name
            + " not found: javaruntime.jar does not match this tool", e);
      }
    }
  }

  static boolean startPool(int n) {
    if (!Pool.available()) {
      System.out.println("--pool ignored: the model has no pomp (compiled "
          + "without --parallel, or onnx-mlir built without pomp)");
      return false;
    }
    for (String v : new String[] {"OMP_THREAD_LIMIT", "OMP_NUM_THREADS"})
      if (System.getenv(v) != null)
        System.out.println("warning: " + v + "=" + System.getenv(v)
            + " in the environment sets the thread limit, not --pool");
    int rc = (Integer) Pool.call("start", n);
    if (rc != Pool.ok && rc != Pool.errOpen)
      throw fail("OMPool.start(" + n + ") failed, rc=" + rc);
    System.out.println("pomp pool started, limit " + Pool.call("getThreadLimit")
        + " (requested " + n + "), " + Pool.call("size")
        + " lent threads in");
    return true;
  }

  // ===========================================================================
  // Data types: those the OMTensor constructors take (inputs), and those its
  // getters read (outputs). Indices are ONNX_TYPE_*; names as in
  // include/onnx-mlir/Runtime/OnnxDataTypeMetaData.inc.

  static final String[] MLIR_NAME = {"undefined", "f32", "ui8", "i8", "ui16",
      "i16", "i32", "i64", "string", "i1", "f16", "f64", "ui32", "ui64",
      "complex64", "complex128", "bf16", "f8e4m3fn", "f8e4m3fnuz", "f8e5m2",
      "ui4", "i4"};
  static final String[] NUMPY_NAME = {"", "float32", "uint8", "int8", "uint16",
      "int16", "int32", "int64", "str", "bool_", "float16", "float64", "uint32",
      "uint64", "complex64", "complex128", "bfloat16", "", "", "", "", ""};
  static final int FLOAT = OMTensor.ONNX_TYPE_FLOAT,
      UINT8 = OMTensor.ONNX_TYPE_UINT8, INT8 = OMTensor.ONNX_TYPE_INT8,
      UINT16 = OMTensor.ONNX_TYPE_UINT16, INT16 = OMTensor.ONNX_TYPE_INT16,
      INT32 = OMTensor.ONNX_TYPE_INT32, INT64 = OMTensor.ONNX_TYPE_INT64,
      STRING = OMTensor.ONNX_TYPE_STRING, BOOL = OMTensor.ONNX_TYPE_BOOL,
      FLOAT16 = OMTensor.ONNX_TYPE_FLOAT16, DOUBLE = OMTensor.ONNX_TYPE_DOUBLE,
      UINT32 = OMTensor.ONNX_TYPE_UINT32, UINT64 = OMTensor.ONNX_TYPE_UINT64;
  static final int TYPES = MLIR_NAME.length;

  static int mlirNameToType(String s) {
    if (s.equals("float"))
      return FLOAT;
    if (s.equals("double"))
      return DOUBLE;
    for (int t = 0; t < TYPES; t++)
      if (s.equals(MLIR_NAME[t]))
        return t;
    return 0;
  }

  static int numpyNameToType(String s) {
    if (s.equals("bool"))
      return BOOL;
    for (int t = 0; t < TYPES; t++)
      if (!NUMPY_NAME[t].isEmpty() && s.equals(NUMPY_NAME[t]))
        return t;
    return 0;
  }

  // ===========================================================================
  // Signature parsing, from the JSON the model gives (as in
  // src/Runtime/OMTensorListHelper.cpp): per input, its type, dims (a
  // symbolic dim is dynamic, -1) and name.

  static final class Sig {
    int type;
    String typeName = "", name = "";
    List<Long> dims = new ArrayList<>();
  }

  static final class Json {
    final String s;
    int p = 0;

    Json(String s) {
      this.s = s;
    }

    void ws() {
      while (p < s.length() && Character.isWhitespace(s.charAt(p)))
        p++;
    }

    boolean eat(char c) {
      ws();
      if (p < s.length() && s.charAt(p) == c) {
        p++;
        return true;
      }
      return false;
    }

    char peek() {
      ws();
      return p < s.length() ? s.charAt(p) : 0;
    }

    String str() {
      if (!eat('"'))
        throw new IllegalArgumentException("string expected at " + p);
      int q = s.indexOf('"', p);
      String r = s.substring(p, q);
      p = q + 1;
      return r;
    }

    long num() {
      ws();
      int q = p;
      while (q < s.length() && (s.charAt(q) == '-' || Character.isDigit(s.charAt(q))))
        q++;
      long v = Long.parseLong(s.substring(p, q));
      p = q;
      return v;
    }
  }

  static List<Sig> parseSignature(String sig) {
    List<Sig> out = new ArrayList<>();
    Json j = new Json(sig);
    if (!j.eat('['))
      throw fail("cannot parse the model's signature: " + sig);
    while (!j.eat(']')) {
      if (j.eat(','))
        continue;
      if (!j.eat('{'))
        throw fail("cannot parse the model's signature: " + sig);
      Sig e = new Sig();
      while (!j.eat('}')) {
        if (j.eat(','))
          continue;
        String key = j.str();
        j.eat(':');
        if (key.equals("type")) {
          e.typeName = j.str();
          e.type = mlirNameToType(e.typeName);
        } else if (key.equals("dims")) {
          j.eat('[');
          while (!j.eat(']')) {
            if (j.eat(','))
              continue;
            if (j.peek() == '"') {
              j.str(); // symbolic: dynamic
              e.dims.add(-1L);
            } else
              e.dims.add(j.num());
          }
        } else if (key.equals("name"))
          e.name = j.str();
        else
          j.str();
      }
      out.add(e);
    }
    return out;
  }

  // ===========================================================================
  // --shape-info and --lower-bound / --upper-bound, with the grammar and
  // errors of src/Runtime/OMTensorListHelper.cpp.

  static List<List<Long>> parseShapeInfo(String info, int numInputs) {
    List<List<Long>> over = new ArrayList<>();
    for (int i = 0; i < numInputs; i++)
      over.add(new ArrayList<>());
    if (info.isEmpty())
      return over;
    for (String entry : info.split(",")) {
      String[] parts = entry.split(":", -1);
      if (parts.length != 2)
        throw fail("Expected one ':' separator in '" + entry + "'");
      long lo, hi;
      String idx = parts[0].trim();
      try {
        int dash = idx.indexOf('-', 1); // a leading '-' is -1
        lo = Long.parseLong((dash > 0 ? idx.substring(0, dash) : idx).trim());
        hi = dash > 0 ? Long.parseLong(idx.substring(dash + 1).trim()) : lo;
      } catch (NumberFormatException e) {
        throw fail("Failed to parse input ID from '" + entry + "'");
      }
      if (lo != -1 && (lo < 0 || lo >= numInputs))
        throw fail("Input ID " + lo + " out of range (must be -1 or 0.."
            + (numInputs - 1) + ")");
      if (lo >= 0 && (hi < lo || hi >= numInputs))
        throw fail("Range end " + hi + " invalid (must be " + lo + ".."
            + (numInputs - 1) + ")");
      List<Long> dims = new ArrayList<>();
      for (String d : parts[1].split("x")) {
        long v;
        try {
          v = Long.parseLong(d.trim());
        } catch (NumberFormatException e) {
          throw fail("Failed to parse dimension from '" + d + "'");
        }
        if (v < -1)
          throw fail("expected dimension value: -1 or positive, got " + v);
        dims.add(v);
      }
      long first = lo == -1 ? 0 : lo, last = lo == -1 ? numInputs - 1 : hi;
      for (long i = first; i <= last; i++)
        over.set((int) i, dims);
    }
    return over;
  }

  static void applyShapeInfo(List<Sig> sigs, List<List<Long>> over) {
    for (int i = 0; i < sigs.size(); i++) {
      List<Long> shape = sigs.get(i).dims, o = over.get(i);
      if (o.isEmpty())
        continue;
      for (int d = 0; d < shape.size() && d < o.size(); d++) {
        long s = shape.get(d), v = o.get(d);
        if (s >= 0 && v >= 0 && s != v)
          throw fail("tensor " + i + " dim " + d + ": signature value " + s
              + " conflicts with shapeInfo value " + v);
        if (s < 0 && v >= 0)
          shape.set(d, v);
        else if (s < 0)
          throw fail("tensor " + i + " dim " + d + " is dynamic in both signature "
              + "and shapeInfo; provide a static value");
      }
    }
  }

  static double defaultLB(int t) {
    if (t == FLOAT || t == DOUBLE || t == FLOAT16)
      return -0.1;
    if (t == INT8 || t == INT16 || t == INT32 || t == INT64)
      return -10.0;
    return 0.0;
  }

  static double defaultUB(int t) {
    if (t == FLOAT || t == DOUBLE || t == FLOAT16)
      return 0.1;
    if (t == BOOL)
      return 1.0;
    if (t == STRING)
      return 63.0;
    return 10.0;
  }

  static void parseBounds(String bounds, double[] arr) {
    if (bounds.isEmpty())
      return;
    for (String entry : bounds.split(",")) {
      String[] parts = entry.split(":", -1);
      if (parts.length != 2)
        throw fail("Expected one ':' separator in bound entry '" + entry + "'");
      String name = parts[0].trim();
      if (name.isEmpty())
        throw fail("Empty type name in bound entry '" + entry + "'");
      double v;
      try {
        v = Double.parseDouble(parts[1].trim());
      } catch (NumberFormatException e) {
        throw fail("Failed to parse bound value from '" + parts[1] + "'");
      }
      int t = numpyNameToType(name);
      if (t == 0)
        throw fail("Unknown type name '" + name + "' in bound override");
      arr[t] = v;
    }
  }

  // ===========================================================================
  // Random inputs: values in [lo, hi], integers included at both ends (as
  // std::uniform_int_distribution), floats in [lo, hi). Same seed, same
  // values on every platform, but not the values of the C++ runtime.

  static OMTensor randomTensor(Sig s, double lo, double hi, Random rnd) {
    long[] shape = new long[s.dims.size()];
    long n = 1;
    for (int d = 0; d < shape.length; d++) {
      shape[d] = s.dims.get(d);
      n *= shape[d];
    }
    if (n > Integer.MAX_VALUE)
      throw fail("input " + s.name + " has " + n + " elements: too large for Java");
    int len = (int) n;
    switch (s.type) {
    case FLOAT: {
      float[] a = new float[len];
      for (int k = 0; k < len; k++)
        a[k] = (float) real(lo, hi, rnd);
      return new OMTensor(a, shape);
    }
    case DOUBLE: {
      double[] a = new double[len];
      for (int k = 0; k < len; k++)
        a[k] = real(lo, hi, rnd);
      return new OMTensor(a, shape);
    }
    case INT64: {
      long[] a = new long[len];
      for (int k = 0; k < len; k++)
        a[k] = integer(lo, hi, rnd);
      return new OMTensor(a, shape);
    }
    case INT32: {
      int[] a = new int[len];
      for (int k = 0; k < len; k++)
        a[k] = (int) integer(lo, hi, rnd);
      return new OMTensor(a, shape);
    }
    case INT16: {
      short[] a = new short[len];
      for (int k = 0; k < len; k++)
        a[k] = (short) integer(lo, hi, rnd);
      return new OMTensor(a, shape);
    }
    case INT8:
    case BOOL: {
      byte[] a = new byte[len];
      for (int k = 0; k < len; k++)
        a[k] = (byte) integer(lo, hi, rnd);
      return new OMTensor(a, shape, s.type == BOOL);
    }
    default:
      throw fail("input " + s.name + " has type " + s.typeName
          + ", which the Java API (OMTensor) cannot create");
    }
  }

  static double real(double lo, double hi, Random rnd) {
    return lo == hi ? lo : lo + (hi - lo) * rnd.nextDouble();
  }

  static long integer(double lo, double hi, Random rnd) {
    long l = (long) lo, h = (long) hi; // truncated, as static_cast in C++
    if (l >= h)
      return l;
    return l + (long) Math.floor(rnd.nextDouble() * ((double) h - l + 1));
  }

  // ===========================================================================
  // Printing.

  static String ordinal(int n) {
    String[] suffix = {"th", "st", "nd", "rd", "th"};
    String s = suffix[Math.min(n % 10, 4)];
    if (n % 100 >= 11 && n % 100 <= 13)
      s = "th";
    return n + s;
  }

  // C's printf("%g"), which the C++ runtime uses for the value range.
  static String g(double v) {
    if (v == 0)
      return "0";
    if (Double.isNaN(v) || Double.isInfinite(v))
      return Double.toString(v);
    BigDecimal b = new BigDecimal(v).round(new MathContext(6));
    int exp = b.precision() - b.scale() - 1;
    if (exp >= -4 && exp < 6)
      return b.stripTrailingZeros().toPlainString();
    String m = b.movePointLeft(exp).stripTrailingZeros().toPlainString();
    return m + "e" + (exp < 0 ? "-" : "+") + (Math.abs(exp) < 10 ? "0" : "")
        + Math.abs(exp);
  }

  // Python's repr of a float: the shortest digits that read back the same
  // value (Java's Double.toString gives those too), in Python's layout:
  // positional for exponents -4..15, else d.ddde-XX.
  static String py(double v) {
    if (v == 0)
      return "0.0";
    BigDecimal b = new BigDecimal(Double.toString(Math.abs(v)));
    int exp = b.precision() - b.scale() - 1;
    String r;
    if (exp >= -4 && exp < 16) {
      r = b.stripTrailingZeros().toPlainString();
      if (!r.contains("."))
        r += ".0";
    } else {
      String digits = b.unscaledValue().toString().replaceAll("0+$", "");
      r = digits.charAt(0) + (digits.length() > 1 ? "." + digits.substring(1) : "")
          + "e" + (exp < 0 ? "-" : "+") + (Math.abs(exp) < 10 ? "0" : "")
          + Math.abs(exp);
    }
    return (v < 0 ? "-" : "") + r;
  }

  static String numpyType(int t) {
    return t == BOOL ? "bool" : (t < TYPES ? NUMPY_NAME[t] : "unknown");
  }

  // Element k of a tensor as a string, or null if the Java API cannot read
  // the tensor's type. The data is read once; strings are made only for the
  // elements printed.
  static LongFunction<String> element(OMTensor t) {
    switch (t.getDataType()) {
    case FLOAT: {
      float[] a = t.getFloatData();
      return k -> Float.toString(a[(int) k]);
    }
    case DOUBLE: {
      double[] a = t.getDoubleData();
      return k -> Double.toString(a[(int) k]);
    }
    case INT64: {
      long[] a = t.getLongData();
      return k -> Long.toString(a[(int) k]);
    }
    case UINT64: {
      long[] a = t.getLongData();
      return k -> Long.toUnsignedString(a[(int) k]);
    }
    case INT32: {
      int[] a = t.getIntData();
      return k -> Integer.toString(a[(int) k]);
    }
    case UINT32: {
      int[] a = t.getIntData();
      return k -> Integer.toUnsignedString(a[(int) k]);
    }
    case INT16: {
      short[] a = t.getShortData();
      return k -> Integer.toString(a[(int) k]);
    }
    case UINT16: {
      short[] a = t.getShortData();
      return k -> Integer.toString(a[(int) k] & 0xffff);
    }
    case INT8: {
      byte[] a = t.getByteData();
      return k -> Integer.toString(a[(int) k]);
    }
    case UINT8: {
      byte[] a = t.getByteData();
      return k -> Integer.toString(a[(int) k] & 0xff);
    }
    case BOOL: {
      byte[] a = t.getBoolData();
      return k -> a[(int) k] != 0 ? "True" : "False";
    }
    default:
      return null;
    }
  }

  // Nested brackets, as numpy prints: values right-aligned to the width of
  // the widest printed value, lines wrapped at 75 characters, rows indented
  // under their bracket, a blank line between blocks of rank 3 and more, and
  // beyond 1000 values only the first and last 3 entries of each dimension.
  static final int LINE_WIDTH = 75;

  static String format(LongFunction<String> el, long[] shape) {
    if (shape.length == 0)
      return el.apply(0);
    long n = 1;
    for (long d : shape)
      n *= d;
    boolean summarize = n > 1000;
    int[] width = {0};
    forPrinted(shape, 0, 0, summarize,
        k -> width[0] = Math.max(width[0], el.apply(k).length()));
    StringBuilder sb = new StringBuilder();
    format(sb, el, shape, 0, 0, summarize, width[0]);
    return sb.toString();
  }

  static long stride(long[] shape, int dim) {
    long stride = 1;
    for (int d = dim + 1; d < shape.length; d++)
      stride *= shape[d];
    return stride;
  }

  // Calls f with the offset of each element printed: all of them, or, when
  // summarizing, those among the first and last 3 entries of each dimension.
  static void forPrinted(long[] shape, int dim, long offset, boolean summarize,
      LongConsumer f) {
    long n = shape[dim], stride = stride(shape, dim);
    for (long i = 0; i < n; i++) {
      if (summarize && n > 6 && i == 3)
        i = n - 3;
      if (dim == shape.length - 1)
        f.accept(offset + i);
      else
        forPrinted(shape, dim + 1, offset + i * stride, summarize, f);
    }
  }

  static void format(StringBuilder sb, LongFunction<String> el, long[] shape,
      int dim, long offset, boolean summarize, int width) {
    long n = shape[dim], stride = stride(shape, dim);
    boolean last = dim == shape.length - 1;
    String rowSep = "\n".repeat(Math.max(1, shape.length - dim - 1))
                    + " ".repeat(dim + 1);
    sb.append('[');
    int lineStart = sb.lastIndexOf("\n") + 1;
    for (long i = 0; i < n; i++) {
      if (summarize && n > 6 && i == 3) {
        sb.append("...").append(last ? " " : rowSep);
        i = n - 4;
        continue;
      }
      if (last) {
        String x = el.apply(offset + i);
        String cell = " ".repeat(width - x.length()) + x;
        if (i > 0 && sb.length() - lineStart + 1 + cell.length() + 1 > LINE_WIDTH) {
          sb.append('\n').append(" ".repeat(dim + 1));
          lineStart = sb.length() - (dim + 1);
        } else if (i > 0)
          sb.append(' ');
        sb.append(cell);
      } else {
        format(sb, el, shape, dim + 1, offset + i * stride, summarize, width);
        if (i < n - 1)
          sb.append(rowSep);
      }
    }
    sb.append(']');
  }

  static void printTensor(String what, int i, String name, OMTensor t) {
    long[] shape = t.getShape();
    StringBuilder dims = new StringBuilder();
    for (long d : shape)
      dims.append(d).append('x');
    LongFunction<String> el = element(t);
    String body = el == null ? "(type " + MLIR_NAME[t.getDataType()]
                                  + " cannot be read with the Java API)"
                             : format(el, shape);
    System.out.println("The " + ordinal(i + 1) + " " + what + " " + name + ":["
        + dims + numpyType(t.getDataType()) + "] is: \n " + body + " \n");
  }

  // ===========================================================================
  // Statistics, as RunONNXModel.py's process_perf_results.

  static String stats(double[] d) {
    DoubleSummaryStatistics st = Arrays.stream(d).summaryStatistics();
    double mean = st.getAverage(), var = 0;
    for (double x : d)
      var += (x - mean) * (x - mean);
    return String.format(" min, %.6e, max, %.6e, mean, %.6e, stdev, %.6e",
        st.getMin(), st.getMax(), mean, Math.sqrt(var / d.length));
  }

  // Without the top and bottom quarter, as data_without_top_bottom_quartile(
  // data, 25): at least one value always remains.
  static double[] withoutQuartiles(double[] d) {
    double[] s = d.clone();
    Arrays.sort(s);
    int trim = s.length / 4;
    return Arrays.copyOfRange(s, trim, s.length - trim);
  }

  // ===========================================================================

  public static void main(String[] args) throws Exception {
    parseArgs(args);
    if (loadModel != null && System.getenv(RELAUNCHED) == null) {
      relaunchWithModel(args);
      return;
    }

    // Load the model: its first call loads the library in the jar.
    try {
      Class.forName("com.ibm.onnxmlir.OMModel", false,
          RunONNXModelJava.class.getClassLoader());
    } catch (ClassNotFoundException e) {
      throw fail("no model on the class path: use --load-model model.jar, or "
          + "java -cp model.jar" + File.pathSeparator
          + "RunONNXModelJava.jar RunONNXModelJava");
    }
    System.out.println("Loading the compiled model ...");
    long t0 = System.nanoTime();
    String inSig = OMModel.inputSignature();
    String outSig = OMModel.outputSignature();
    System.out.println("  took  " + (System.nanoTime() - t0) / 1e9
        + "  seconds.\n");
    List<Sig> inputs = parseSignature(inSig);
    List<Sig> outputs = parseSignature(outSig);
    if (printSignatures) {
      System.out.println("Model's input signature:  " + inSig.trim());
      System.out.println("Model's output signature:  " + outSig.trim());
    }
    if (printCompilationInfo)
      System.out.println("Compilation info stored in the compiled model:  "
          + OMModel.compilationInfo().trim());

    // Inputs.
    applyShapeInfo(inputs, parseShapeInfo(shapeInfo, inputs.size()));
    double[] lb = new double[TYPES], ub = new double[TYPES];
    for (int t = 0; t < TYPES; t++) {
      lb[t] = defaultLB(t);
      ub[t] = defaultUB(t);
    }
    parseBounds(lowerBound, lb);
    parseBounds(upperBound, ub);
    Random rnd = seed >= 0 ? new Random(seed) : new Random();
    OMTensor[] in = new OMTensor[inputs.size()];
    for (int i = 0; i < in.length; i++) {
      Sig s = inputs.get(i);
      for (int d = 0; d < s.dims.size(); d++)
        if (s.dims.get(d) < 0)
          throw fail("tensor " + i + " dim " + d + " is dynamic; cannot allocate "
              + "data — provide a concrete value via --shape-info");
      // First, so that a type OMTensor cannot create fails before its line.
      in[i] = randomTensor(s, lb[s.type], ub[s.type], rnd);
      StringBuilder sh = new StringBuilder();
      for (long d : s.dims)
        sh.append(' ').append(d);
      System.out.println("Input " + i + ": tensor of " + MLIR_NAME[s.type]
          + " with shape" + sh + ", value range [" + g(lb[s.type]) + ", "
          + g(ub[s.type]) + "]");
    }
    if (printInput)
      for (int i = 0; i < in.length; i++)
        printTensor("input", i, inputs.get(i).name, in[i]);
    OMTensorList input = new OMTensorList(in);

    // Pool, then runs.
    boolean pooled = pool > 0 && startPool(pool);
    System.out.println("Running inference ...");
    OMTensorList out = null;
    for (int i = 0; i < warmup; i++) {
      long s = System.nanoTime();
      out = OMModel.mainGraph(input);
      System.out.println("  " + ordinal(i + 1) + " warmup: "
          + py((System.nanoTime() - s) / 1e9) + " seconds");
    }
    double[] perf = new double[iterations];
    for (int i = 0; i < iterations; i++) {
      long s = System.nanoTime();
      out = OMModel.mainGraph(input);
      perf[i] = (System.nanoTime() - s) / 1e9;
      System.out.println("  " + ordinal(i + 1) + " iteration, " + py(perf[i])
          + ", seconds");
    }
    if (iterations > 1) {
      System.out.println("  Statistics 1 (excluding warmup)," + stats(perf));
      System.out.println("  Statistics 2 (no warmup/quart.),"
          + stats(withoutQuartiles(perf)));
    }
    if (printOutput) {
      OMTensor[] o = out.getOmtArray();
      for (int i = 0; i < o.length; i++)
        printTensor("output", i,
            i < outputs.size() ? outputs.get(i).name : "output_" + i, o[i]);
    }
    if (pooled)
      Pool.call("stop");
  }
}
