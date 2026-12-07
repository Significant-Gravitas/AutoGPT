"""XMLParserBlock, which parses the XML a workflow hands it with gravitasml.

Properties, for any text:
- the block raises only ValueError, which reports the input as the user's
  mistake rather than the platform's;
- it yields one output, parsed_xml, holding a dict, as its schema declares.

Input: the XML, as UTF-8.
"""

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.blocks.xml_parser", "gravitasml"):
    from backend.blocks.xml_parser import XMLParserBlock

BLOCK = XMLParserBlock()


def test_one_input(data: bytes) -> None:
    run = BLOCK.run(XMLParserBlock.Input(input_xml=text(data)))
    outputs = []
    # The block never awaits, so its generator runs without an event loop.
    while True:
        try:
            run.__anext__().send(None)
        except StopIteration as step:
            outputs.append(step.value)
        except StopAsyncIteration:
            break
        except ValueError:
            return
        else:
            raise AssertionError("The block awaited; drive it with an event loop")
    if len(outputs) != 1 or outputs[0][0] != "parsed_xml":
        raise AssertionError(f"Yielded {outputs!r}")
    if not isinstance(outputs[0][1], dict):
        raise AssertionError(f"Yielded parsed_xml {outputs[0][1]!r}")


if __name__ == "__main__":
    fuzz(test_one_input)
