package ssl.levjepa;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

/** OrtApi 17 CPU bridge using Java 21 FFM; no JNI dependency or Python IPC.
 * ABI: https://onnxruntime.ai/docs/api/c/onnxruntime__c__api_8h_source.html
 * Supports the legacy dummy and the five-input tactical graph.
 */
public final class NativeOnnxScorer implements AutoCloseable {
    private final Arena arena = Arena.ofShared();
    private final Linker linker = Linker.nativeLinker();
    private final MemorySegment api;
    private final MethodHandle errorMessage, releaseStatus, releaseValue, releaseSession, releaseMemory, releaseOptions, releaseEnv;
    private final MethodHandle createTensor, run, tensorData, tensorShape, dimensionCount, dimensions, elementType, releaseShape;
    private MemorySegment env = MemorySegment.NULL, options = MemorySegment.NULL;
    private MemorySegment memory = MemorySegment.NULL, session = MemorySegment.NULL;
    public final String version;

    private static MemorySegment pointer(Object value) { return (MemorySegment) value; }

    private static Object call(MethodHandle method, Object... args) {
        try { return method.invokeWithArguments(args); }
        catch (Throwable error) { throw new IllegalStateException("ORT FFM invocation failed", error); }
    }

    private MethodHandle function(long index, FunctionDescriptor signature) {
        return linker.downcallHandle(api.getAtIndex(ValueLayout.ADDRESS, index), signature);
    }

    private MethodHandle statusFunction(long index, java.lang.foreign.MemoryLayout... args) {
        return function(index, FunctionDescriptor.of(ValueLayout.ADDRESS, args));
    }

    private MethodHandle release(long index) {
        return function(index, FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
    }

    private void check(Object result) {
        var status = pointer(result);
        if (status.address() != 0) {
            String message = pointer(call(errorMessage, status)).reinterpret(65536).getUtf8String(0);
            call(releaseStatus, status);
            throw new IllegalStateException("ONNX Runtime: " + message);
        }
    }

    public NativeOnnxScorer(Path model, Path runtime) {
        this(model, runtime, 1);
    }

    public NativeOnnxScorer(Path model, Path runtime, int threads) {
        if (threads < 1) throw new IllegalArgumentException("ORT requires a positive explicit thread count");
        var library = SymbolLookup.libraryLookup(runtime, arena);
        var getBase = linker.downcallHandle(library.find("OrtGetApiBase").orElseThrow(), FunctionDescriptor.of(ValueLayout.ADDRESS));
        var base = pointer(call(getBase)).reinterpret(16);
        var getApi = linker.downcallHandle(base.getAtIndex(ValueLayout.ADDRESS, 0),
                FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
        var getVersion = linker.downcallHandle(base.getAtIndex(ValueLayout.ADDRESS, 1), FunctionDescriptor.of(ValueLayout.ADDRESS));
        version = pointer(call(getVersion)).reinterpret(256).getUtf8String(0);
        var apiPointer = pointer(call(getApi, 17));
        if (apiPointer.address() == 0) throw new IllegalStateException("OrtApi 17 unavailable");
        api = apiPointer.reinterpret(101 * 8L);
        errorMessage = statusFunction(2, ValueLayout.ADDRESS);
        releaseEnv = release(92); releaseStatus = release(93); releaseMemory = release(94);
        releaseSession = release(95); releaseValue = release(96); releaseOptions = release(100);
        createTensor = statusFunction(49, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
                ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.ADDRESS);
        run = statusFunction(9, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS);
        tensorData = statusFunction(51, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
        tensorShape = statusFunction(65, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
        dimensionCount = statusFunction(61, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
        dimensions = statusFunction(62, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG);
        elementType = statusFunction(60, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
        releaseShape = release(99);
        var output = arena.allocate(ValueLayout.ADDRESS);
        try {
            check(call(statusFunction(3, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                    3, arena.allocateUtf8String("ssl-tactical-java"), output));
            env = output.get(ValueLayout.ADDRESS, 0);
            check(call(statusFunction(6, ValueLayout.ADDRESS), env));
            check(call(statusFunction(10, ValueLayout.ADDRESS), output));
            options = output.get(ValueLayout.ADDRESS, 0);
            check(call(statusFunction(24, ValueLayout.ADDRESS, ValueLayout.JAVA_INT), options, threads));
            check(call(statusFunction(25, ValueLayout.ADDRESS, ValueLayout.JAVA_INT), options, 1));
            check(call(statusFunction(23, ValueLayout.ADDRESS, ValueLayout.JAVA_INT), options, 99));
            check(call(statusFunction(69, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS), 1, 0, output));
            memory = output.get(ValueLayout.ADDRESS, 0);
            var path = model.toAbsolutePath().toString().toCharArray();
            var widePath = arena.allocate((path.length + 1L) * 2, 2);
            for (int i = 0; i < path.length; i++) widePath.setAtIndex(ValueLayout.JAVA_CHAR, i, path[i]);
            check(call(statusFunction(7, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
                    env, widePath, options, output));
            session = output.get(ValueLayout.ADDRESS, 0);
        } catch (RuntimeException error) { close(); throw error; }
    }

    public synchronized float[][] score(float[][] candidates) {
        if (candidates.length < 1) throw new IllegalArgumentException("Empty candidate set");
        var flat = new float[candidates.length * 64];
        for (int row = 0; row < candidates.length; row++) {
            if (candidates[row].length != 64) throw new IllegalArgumentException("Dummy requires 64 input features");
            System.arraycopy(candidates[row], 0, flat, row * 64, 64);
        }
        requireFinite(flat);
        try (var buffers = Arena.ofConfined()) {
            var input = new Input("candidates", buffers.allocateArray(ValueLayout.JAVA_FLOAT, flat), 1,
                    new long[]{candidates.length, 64});
            return evaluate(buffers, new long[]{candidates.length, 3}, input);
        }
    }

    /** Score one causal layout with five legal descriptors. Arrays use the exported row-major order. */
    public synchronized float[][] scoreSupport(float[] history, byte[] valid, byte[] opponent,
                                                float[] actions, long[] controlled) {
        int entities = valid.length;
        if (entities < 3 || entities > 23 || opponent.length != entities || valid[0] != 1 || opponent[0] != 0
                || history.length != 16 * entities * 24 || actions.length != 5 * 8 || controlled.length != 5)
            throw new IllegalArgumentException("Invalid tactical tensor shape or ball slot");
        boolean hasOpponent = false;
        for (int entity = 0; entity < entities; entity++) {
            byte present = valid[entity], other = opponent[entity];
            if (present < 0 || present > 1 || other < 0 || other > present)
                throw new IllegalArgumentException("Invalid tactical entity masks");
            hasOpponent |= other == 1;
        }
        if (!hasOpponent) throw new IllegalArgumentException("At least one valid opponent is required");
        for (long slot : controlled) {
            if (slot <= 0 || slot >= entities || valid[(int) slot] != 1 || opponent[(int) slot] != 0)
                throw new IllegalArgumentException("Controlled slot must be a valid ally");
        }
        requireFinite(history);
        requireFinite(actions);
        try (var buffers = Arena.ofConfined()) {
            return evaluate(buffers, new long[]{1, 5, 8},
                    new Input("history", buffers.allocateArray(ValueLayout.JAVA_FLOAT, history), 1, new long[]{1, 16, entities, 24}),
                    new Input("valid", buffers.allocateArray(ValueLayout.JAVA_BYTE, valid), 9, new long[]{1, entities}),
                    new Input("opponent", buffers.allocateArray(ValueLayout.JAVA_BYTE, opponent), 9, new long[]{1, entities}),
                    new Input("actions", buffers.allocateArray(ValueLayout.JAVA_FLOAT, actions), 1, new long[]{1, 5, 8}),
                    new Input("controlled", buffers.allocateArray(ValueLayout.JAVA_LONG, controlled), 7, new long[]{1, 5}));
        }
    }

    private record Input(String name, MemorySegment data, int type, long[] shape) { }

    /** Read only Q for the embedded deadline path. Both graph outputs remain portable. */
    public synchronized float[] scorePlays(float[] history, byte[] valid, byte[] legal) {
        if (history.length != 16 * 23 * 26 || valid.length != 23 || valid[0] != 1 || legal.length != 6 || legal[0] != 1)
            throw new IllegalArgumentException("Invalid play-selector tensor shape or native legality");
        for (byte bit : valid) if (bit != 0 && bit != 1) throw new IllegalArgumentException("Invalid entity mask");
        for (byte bit : legal) if (bit != 0 && bit != 1) throw new IllegalArgumentException("Invalid play mask");
        requireFinite(history);
        try (var buffers = Arena.ofConfined()) {
            return evaluate(buffers, "q_values", new long[]{1, 6},
                    new Input("history", buffers.allocateArray(ValueLayout.JAVA_FLOAT, history), 1, new long[]{1, 16, 23, 26}),
                    new Input("valid", buffers.allocateArray(ValueLayout.JAVA_BYTE, valid), 9, new long[]{1, 23}),
                    new Input("legal_plays", buffers.allocateArray(ValueLayout.JAVA_BYTE, legal), 9, new long[]{1, 6}))[0];
        }
    }

    private static void requireFinite(float[] values) {
        for (float value : values) if (!Float.isFinite(value)) throw new IllegalArgumentException("Nonfinite ONNX tensor");
    }

    private float[][] evaluate(Arena buffers, long[] expectedShape, Input... inputs) {
        return evaluate(buffers, "outcomes", expectedShape, inputs);
    }

    private float[][] evaluate(Arena buffers, String outputName, long[] expectedShape, Input... inputs) {
        if (session.address() == 0) throw new IllegalStateException("Closed ONNX session");
        var values = buffers.allocateArray(ValueLayout.ADDRESS, inputs.length);
        var names = buffers.allocateArray(ValueLayout.ADDRESS, inputs.length);
        var output = buffers.allocate(ValueLayout.ADDRESS);
        try {
            for (int i = 0; i < inputs.length; i++) {
                Input input = inputs[i];
                var shape = buffers.allocateArray(ValueLayout.JAVA_LONG, input.shape());
                check(call(createTensor, memory, input.data(), input.data().byteSize(), shape,
                        (long) input.shape().length, input.type(), values.asSlice(i * ValueLayout.ADDRESS.byteSize())));
                names.setAtIndex(ValueLayout.ADDRESS, i, buffers.allocateUtf8String(input.name()));
            }
            var resultNames = buffers.allocate(ValueLayout.ADDRESS);
            resultNames.set(ValueLayout.ADDRESS, 0, buffers.allocateUtf8String(outputName));
            check(call(run, session, MemorySegment.NULL, names, values, (long) inputs.length, resultNames, 1L, output));
            return readOutput(buffers, output.get(ValueLayout.ADDRESS, 0), expectedShape);
        } finally {
            for (int i = 0; i < inputs.length; i++) {
                var value = values.getAtIndex(ValueLayout.ADDRESS, i);
                if (value.address() != 0) call(releaseValue, value);
            }
            var value = output.get(ValueLayout.ADDRESS, 0);
            if (value.address() != 0) call(releaseValue, value);
        }
    }

    private float[][] readOutput(Arena buffers, MemorySegment output, long[] expectedShape) {
        var address = buffers.allocate(ValueLayout.ADDRESS);
        check(call(tensorShape, output, address));
        var info = address.get(ValueLayout.ADDRESS, 0);
        try {
            var rank = buffers.allocate(ValueLayout.JAVA_LONG);
            var type = buffers.allocate(ValueLayout.JAVA_INT);
            check(call(dimensionCount, info, rank));
            check(call(elementType, info, type));
            if (rank.get(ValueLayout.JAVA_LONG, 0) != expectedShape.length || type.get(ValueLayout.JAVA_INT, 0) != 1)
                throw new IllegalStateException("ONNX output rank or element type differs from the contract");
            var dims = buffers.allocateArray(ValueLayout.JAVA_LONG, expectedShape.length);
            check(call(dimensions, info, dims, (long) expectedShape.length));
            for (int i = 0; i < expectedShape.length; i++) {
                if (dims.getAtIndex(ValueLayout.JAVA_LONG, i) != expectedShape[i])
                    throw new IllegalStateException("ONNX output dimensions differ from the contract");
            }
        } finally { call(releaseShape, info); }
        check(call(tensorData, output, address));
        int rows = (int) expectedShape[expectedShape.length - 2];
        int columns = (int) expectedShape[expectedShape.length - 1];
        var data = address.get(ValueLayout.ADDRESS, 0).reinterpret((long) rows * columns * 4);
        var flat = data.toArray(ValueLayout.JAVA_FLOAT);
        requireFinite(flat);
        var result = new float[rows][columns];
        for (int row = 0; row < rows; row++) System.arraycopy(flat, row * columns, result[row], 0, columns);
        return result;
    }

    @Override public synchronized void close() {
        if (session.address() != 0) call(releaseSession, session);
        if (memory.address() != 0) call(releaseMemory, memory);
        if (options.address() != 0) call(releaseOptions, options);
        if (env.address() != 0) call(releaseEnv, env);
        session = memory = options = env = MemorySegment.NULL;
        if (arena.scope().isAlive()) arena.close();
    }
}
