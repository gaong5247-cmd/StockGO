import math
import pathlib
import struct
import subprocess
import sys
import tempfile


def run(exe, commands, *args):
    r = subprocess.run([exe, *args], input='\n'.join(commands) + '\n',
                       text=True, capture_output=True, timeout=30, check=True)
    responses = r.stdout.strip().split('\n\n')
    assert len(responses) == len(commands), (r.stdout, r.stderr)
    return responses


def main():
    exe = sys.argv[1]
    commands = ['1 protocol_version', '2 name', '3 boardsize 9', '4 clear_board',
                '5 play w B8', '6 play b B9', '7 play b A8', '8 play b C8',
                '9 play b B7', '10 play w B8', '11 undo', '12 genmove b',
                '13 clear_board', '14 komi 7.5', '15 play b pass',
                '16 play w pass', '17 final_score', '18 quit']
    out = run(exe, commands, '--time-ms', '100')
    assert out[0] == '=1 2' and out[1] == '=2 StockGO', out
    assert out[9].startswith('?10 illegal move'), out
    assert all(s.startswith('=') for i, s in enumerate(out) if i != 9), out
    assert out[16] == '=17 W+7.5', out
    # Test binary layout and value computation using a deterministic synthetic net.
    # It is intentionally NOT a playable trained network.
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / 'test.nnue'
        f, h, hidden = 361 * 8, 128, 64
        data = bytearray(struct.pack('<8s4I', b'SGNNUE01', f, h, hidden, 256))
        data.extend(bytes(2 * (f * h + h)))
        data.extend(bytes(4 * (hidden * (2 * h + 2) + hidden)))
        data.extend(bytes(4 * hidden))
        data.extend(struct.pack('<f', .25))
        data.extend(bytes(4 * hidden))
        data.extend(struct.pack('<f', -.5))
        data.extend(bytes(4 * (362 * hidden + 362)))
        path.write_bytes(data)
        o = run(exe, ['stockgo_eval', 'play b D4', 'stockgo_eval', 'quit'],
                '--net', str(path), '--time-ms', '100')
        expected = int(9900 * (.9 * math.tanh(.25) + .1 * math.tanh(-.5)))
        assert abs(int(o[0].split()[1]) - expected) <= 1, o
        assert o[0] == o[2], o
        scalar = run(exe, ['stockgo_nnue_backend', 'stockgo_eval', 'quit'],
                     '--net', str(path), '--nnue-backend', 'scalar')
        assert scalar[0] == '= scalar' and scalar[1] == o[0], scalar
        auto = run(exe, ['stockgo_nnue_backend', 'stockgo_eval', 'quit'],
                   '--net', str(path), '--nnue-backend', 'auto')
        assert auto[0] in ('= scalar', '= avx2') and auto[1] == o[0], auto
        # Zero relational coefficients preserve original net predictions.
        rel=pathlib.Path(d)/'rel.nnue'
        original=bytes(data)
        rel.write_bytes(struct.pack('<8s4I',b'SGNNUE02',f+361*12,h,hidden,256)
            +original[24:24+2*f*h]+bytes(2*361*12*h)
            +original[24+2*f*h:]+bytes(12*4))
        z=run(exe,['stockgo_net_format','stockgo_eval','play b D4','stockgo_eval','stockgo_local_features','quit'],
              '--net',str(rel),'--nnue-backend','auto')
        assert z[0]=='= SGNNUE02' and z[1]==o[0] and z[3]==o[2],z
        assert len(z[4].split()[1:])==361
        expr=pathlib.Path(d)/'expr.nnue'
        expr.write_bytes(b'SGNNUE03'+rel.read_bytes()[8:]+bytes(4*(2*128+32*64+32+64*32+64+28*64+28)))
        z3=run(exe,['stockgo_net_format','stockgo_eval','play b D4','stockgo_eval','quit'],'--net',str(expr))
        assert z3[0]=='= SGNNUE03' and z3[1]==z[1] and z3[3]==z[3],z3

    for mode in ('classic','tactical'):
        x=run(exe,['stockgo_search_mode','boardsize 9','genmove b','quit'],'--search',mode,'--time-ms','20')
        assert x[0]=='= '+mode and all(s.startswith('=') for s in x),x
    print('GTP and NNUE file smoke tests passed')


if __name__ == '__main__':
    main()
